"""Evaluate a command-field lexicon at predeclared neural interpolation weights."""
import argparse
import json
from pathlib import Path

import torch

from fullbudget_train import atomic_save
from hybrid import Lexicon, counts, mix, write_json
from locale_eval import tagged_probs
from locale_model import LOCALE_IDS, load_locale_model
from locale_train import digest
from scale_eval import corpora, load


WEIGHTS=(0.,.25,.5,.75,1.)


@torch.inference_mode()
def predict(lines, lang, lex, model, vocab, weights):
    index={s:i for i,s in enumerate(vocab)}
    hits={w:[None]*len(lines) for w in weights}
    order=sorted(range(len(lines)),key=lambda i:len(lines[i]))
    for o in range(0,len(order),8):
        group=order[o:o+8]
        lengths=[len(lines[i]) for i in group]
        neural=tagged_probs(model,lines,group,lengths,index,LOCALE_IDS[lang])
        lexical=torch.empty_like(neural)
        features=torch.empty((len(lexical),4))
        start=0
        for i,n in zip(group,lengths):
            lex.sentence(lines[i],lexical[start:start+n],features[start:start+n])
            start+=n
        y=torch.tensor([index.get(c,1) for i in group for c in lines[i]])
        for w in weights:
            choices=counts(mix(lexical,neural,w),y)
            for i,h in zip(group,choices.split(lengths)):
                hits[w][i]=[len(h),int(h[:,0].sum()),int(h[:,1].sum()),int(h[0,1])]
    return hits


def score(args, folder, phash):
    trainplan=load(args.project/"results/scale_protocol.json")
    manifest=args.project/"results/scale_data_manifest.json"
    if digest(manifest)!=trainplan["data_manifest_sha256"]:
        raise ValueError("Command training records changed")
    ck=args.project/f"checkpoints/scale/mixed_{args.seed}/{args.step}.pt"
    meta=load(ck.with_suffix(".json"))
    if (meta["arm"]!="mixed" or meta["seed"]!=args.seed or meta["additional_steps"]!=args.step
        or meta["protocol_sha256"]!=digest(args.project/"results/scale_protocol.json")
        or meta["checkpoint_sha256"]!=digest(ck)):
        raise ValueError("Wrong mixed model")
    vocab=load(args.root/"data/vocab.json")
    model=load_locale_model(args.root,ck)
    train=(args.root/"data/train.txt").read_text()
    views,domain_train=corpora(args,load(manifest),train)
    if args.stage=="dev":
        weights=WEIGHTS
        views={"massive":views["massive"]}
    else:
        freeze=load(folder/f"mode_frozen_{args.step}.json")
        if freeze["protocol_sha256"]!=phash:
            raise ValueError("Frozen weight does not match the protocol")
        weights=[freeze["neural_weight"]]
    output=dict(seed=args.seed,step=args.step,stage=args.stage,protocol_sha256=phash,
                checkpoint_sha256=meta["checkpoint_sha256"],datasets={})
    for split,(ids,texts) in views.items():
        result={str(w):{} for w in weights}
        for lang,lines in texts.items():
            lex=Lexicon(domain_train[lang],vocab)
            for w,rows in predict(lines,lang,lex,model,vocab,weights).items():
                result[str(w)][lang]=rows
        if args.stage=="dev":
            baseline=load(folder/"dev_command_count_17_0.json")["datasets"][split]
            if ids!=baseline["ids"] or result["0.0"]!=baseline["rows"]:
                raise ValueError("Domain 7-gram does not reproduce the stand-alone baseline")
        output["datasets"][split]=dict(ids=ids,by_weight=result)
    write_json(folder/f"mode_{args.stage}_{args.seed}_{args.step}.json",output)


def freeze(folder,step,phash):
    records=[load(folder/f"mode_dev_{s}_{step}.json") for s in (17,29,43)]
    if any(r["protocol_sha256"]!=phash for r in records):
        raise ValueError("Weight-search records disagree")
    scores={}
    for w in WEIGHTS:
        rates=[]
        for r in records:
            rows=r["datasets"]["massive"]["by_weight"][str(w)]
            rates.extend(sum(x[2] for x in lang)/sum(x[0] for x in lang) for lang in rows.values())
        scores[w]=100*sum(rates)/len(rates)
    selected=max(WEIGHTS,key=lambda w:(scores[w],-w))
    atomic_save(folder/f"mode_frozen_{step}.json",dict(protocol_sha256=phash,
        neural_weight=selected,dev_top3_percent=scores,step=step))


def summarize(folder,step,phash):
    weight=load(folder/f"mode_frozen_{step}.json")["neural_weight"]
    out=dict(protocol_sha256=phash,additional_steps=step,neural_weight=weight,datasets={})
    seeds=(17,29,43)
    modes=[load(folder/f"mode_test_{s}_{step}.json") for s in seeds]
    controls=[load(folder/f"test_mixed_{s}_{step}.json") for s in seeds]
    count=load(folder/"test_command_count_17_0.json")
    for split in modes[0]["datasets"]:
        base=count["datasets"][split]
        ids=base["ids"]
        langs=sorted(base["rows"])
        for r in modes+controls:
            if r["datasets"][split]["ids"]!=ids:
                raise ValueError("Misaligned mode comparison")
        data={"command_mode":[r["datasets"][split]["by_weight"][str(weight)] for r in modes],
              "shared_lexicon":[r["datasets"][split]["rows"] for r in controls],"command_count":[base["rows"]]}
        draws=torch.randint(len(ids),(2000,len(ids)),generator=torch.Generator().manual_seed(230))
        freq=torch.zeros(draws.shape,dtype=torch.float64)
        freq.scatter_add_(1,draws,torch.ones_like(draws,dtype=torch.float64))
        rates,b={},{}
        expected=torch.tensor([[x[0] for x in base["rows"][l]] for l in langs],dtype=torch.float64)
        for method,items in data.items():
            y=torch.tensor([[r[l] for l in langs] for r in items],dtype=torch.float64)
            if (y[:,:,:,0]!=expected).any():
                raise ValueError("Different character positions")
            avg=y.mean(0)
            n=expected
            rates[method]={k:float(100*(avg[:,:,j].sum(1)/n.sum(1)).mean()) for k,j in (("top1",1),("top3",2))}
            rates[method]["bos_top3"]=float(100*avg[:,:,3].mean())
            b[method]=100*((freq@avg[:,:,2].T)/(freq@n.T)).mean(1)
        deltas={}
        for ctrl in ("shared_lexicon","command_count"):
            d=b["command_mode"]-b[ctrl]
            deltas[ctrl]=dict(pp=rates["command_mode"]["top3"]-rates[ctrl]["top3"],
                             ci95=d.quantile(d.new_tensor([.025,.975])).tolist())
        out["datasets"][split]=dict(aligned_ids=len(ids),positions=int(expected.sum()),metrics=rates,
                                  command_mode_differences=deltas)
    atomic_save(folder/"mode_test_summary.json",out)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("score","freeze","summarize"))
    cli.add_argument("--project",type=Path,required=True)
    cli.add_argument("--step",type=int,required=True)
    cli.add_argument("--root",type=Path)
    cli.add_argument("--archive",type=Path)
    cli.add_argument("--phrases",type=Path)
    cli.add_argument("--seed",type=int,default=17)
    cli.add_argument("--stage",choices=("dev","test"),default="dev")
    a=cli.parse_args()
    torch.set_num_threads(3)
    folder=a.project/"results/scale"
    phash=digest(a.project/"results/scale_mode_protocol.json")
    if a.action=="score":
        score(a,folder,phash)
    elif a.action=="freeze":
        freeze(folder,a.step,phash)
    else:
        summarize(folder,a.step,phash)
