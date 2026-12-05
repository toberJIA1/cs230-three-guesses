"""Score registered development or terminal models at identical text prefixes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import torch

from hybrid import Lexicon, counts, mix, read_split, write_json
from locale_eval import tagged_probs
from locale_model import LOCALE_IDS, load_locale_model
from locale_train import digest
from prepare_massive import LOCALES, SOURCE_SHA256
from scale_data import key
from typing_transfer import SOURCE


def load(path):
    return json.loads(path.read_text())


def corpora(args, manifest, train):
    sys.path.insert(0, str(args.root.resolve()))
    from prepare_data import clean
    if digest(args.archive)!=SOURCE_SHA256 or digest(args.phrases)!=SOURCE["source_sha256"]:
        raise ValueError("External corpus checksum mismatch")
    for line in (args.project/"baseline/data.sha256").read_text().splitlines():
        checksum,name=line.split()
        if digest(args.root/Path(name).relative_to("baseline")) != checksum:
            raise ValueError(f"Changed archived input {name}")
    raw={}
    with tarfile.open(args.archive) as archive:
        for lang, loc in LOCALES.items():
            with archive.extractfile(f"1.0/data/{loc}.jsonl") as stream:
                records=[json.loads(s) for s in stream]
            raw[lang]={int(r["id"]):(r["partition"],clean(r["utt"])) for r in records}
    selected=manifest["command_train_aligned_ids"]
    domain_train={lang:"\n"+"\n".join(data[i][1] for i in selected)+"\n" for lang,data in raw.items()}
    ids=sorted(i for i,(part,s) in raw["en"].items() if part==args.stage)
    if args.stage=="dev":
        ids=sorted(sorted(ids,key=lambda i:hashlib.sha256(f"cs230-scale-dev:{i}".encode()).digest())[:256])
    else:
        old={key(s) for s in train.splitlines()}
        ids=[i for i in ids if all(key(data[i][1]) not in old for data in raw.values())]
    if any(data[i][0]!=args.stage for data in raw.values() for i in ids):
        raise ValueError("Command IDs cross partitions")
    massive={lang:[data[i][1] for i in ids] for lang,data in raw.items()}
    flores=read_split(args.root,"dev" if args.stage=="dev" else "devtest")
    fids=[i for i in range(len(flores["en"])) if args.stage=="test" or i%5 in (3,4)]
    views={"massive":(ids,massive),"flores":(fids,{lang:[rows[i] for i in fids] for lang,rows in flores.items()})}
    if args.stage=="test":
        phrases=args.phrases.read_text().splitlines()
        views["york"]=(list(range(len(phrases))),{"en":phrases})
    return views,domain_train


@torch.inference_mode()
def score(texts, lang, lex, vocab, index, model):
    rows=[None]*len(texts)
    order=sorted(range(len(texts)),key=lambda i:len(texts[i]))
    for offset in range(0,len(order),8):
        group=order[offset:offset+8]
        lengths=[len(texts[i]) for i in group]
        if min(lengths)<1 or max(lengths)>512:
            raise ValueError("Input length outside model support")
        lexical=torch.empty((sum(lengths),len(vocab)))
        feats=torch.empty((sum(lengths),4))
        pos=0
        for i,n in zip(group,lengths):
            lex.sentence(texts[i],lexical[pos:pos+n],feats[pos:pos+n])
            pos+=n
        target=torch.tensor([index.get(ch,1) for i in group for ch in texts[i]])
        scores=lexical if model is None else mix(lexical,tagged_probs(
            model,texts,group,lengths,index,LOCALE_IDS[lang]),.75)
        hits=counts(scores,target)
        if (hits[:,1] & (target==1)).any():
            raise ValueError("OOV target selected")
        for i,h in zip(group,hits.split(lengths)):
            rows[i]=[len(h),int(h[:,0].sum()),int(h[:,1].sum()),int(h[0,1])]
    return rows


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","project","archive","phrases"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--arm",choices=["web","mixed","parent","command_count"],required=True)
    cli.add_argument("--seed",type=int,default=17)
    cli.add_argument("--step",type=int,default=0)
    cli.add_argument("--stage",choices=["dev","test"],required=True)
    cli.add_argument("--study", choices=["scale","scale_control"], default="scale")
    args=cli.parse_args()
    torch.set_num_threads(3)
    res=args.project/"results"
    planfile=res/f"{args.study}_protocol.json"
    plan=load(planfile)
    manifest=res/f"{args.study}_data_manifest.json"
    if digest(manifest)!=plan["data_manifest_sha256"]:
        raise ValueError("Changed data manifest")
    model=None
    ck_hash=None
    if args.arm in plan["arms"]:
        if args.seed not in plan["seeds"] or args.step not in plan["additional_steps"]:
            raise ValueError("Unknown checkpoint")
        ck=args.project/"checkpoints"/args.study/f"{args.arm}_{args.seed}"/f"{args.step}.pt"
        meta=load(ck.with_suffix(".json"))
        if (meta["protocol_sha256"]!=digest(planfile) or meta["additional_steps"]!=args.step or
                meta["parent_sha256"]!=plan["parent_sha256"][str(args.seed)] or
                meta["arm"]!=args.arm or meta["seed"]!=args.seed):
            raise ValueError("Invalid checkpoint metadata")
        ck_hash=meta["checkpoint_sha256"]
    elif args.arm=="parent":
        ck=args.project/f"checkpoints/locale/seed_{args.seed}.pt"
        ck_hash=plan["parent_sha256"][str(args.seed)]
    if ck_hash is not None:
        if digest(ck)!=ck_hash:
            raise ValueError("Checkpoint checksum mismatch")
        model=load_locale_model(args.root,ck)
    train=(args.root/"data/train.txt").read_text()
    views,domain_train=corpora(args,load(manifest),train)
    vocab=load(args.root/"data/vocab.json")
    index={c:i for i,c in enumerate(vocab)}
    shared=Lexicon(train,vocab) if model is not None else None
    result=dict(protocol_sha256=digest(planfile),checkpoint_sha256=ck_hash,arm=args.arm,
                step=args.step,seed=args.seed,stage=args.stage,columns=["n","hits1","hits3","bos_hits3"],datasets={})
    for split,(ids,texts) in views.items():
        rows={}
        for lang,lines in texts.items():
            if len(lines)!=len(ids):
                raise ValueError("Unaligned ID rows")
            lex=shared if shared is not None else Lexicon(domain_train[lang],vocab)
            rows[lang]=score(lines,lang,lex,vocab,index,model)
        result["datasets"][split]=dict(ids=ids,rows=rows)
    out=res/args.study
    out.mkdir(exist_ok=True)
    write_json(out/f"{args.stage}_{args.arm}_{args.seed}_{args.step}.json",result)


if __name__=="__main__":
    main()
