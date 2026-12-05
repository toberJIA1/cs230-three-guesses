"""Post-train the full character model with paired SFT and simulated slate rewards."""
import argparse
from bisect import bisect_right
from itertools import accumulate
import json
import math
from pathlib import Path
import random
import sys
import tarfile

import torch
import torch.nn.functional as F

from fullbudget_train import atomic_save
from hybrid import Lexicon,mix
from locale_model import LOCALE_IDS,load_locale_model
from locale_train import digest
from prepare_massive import LOCALES
from scale_eval import load


def reward_loss(q, y, draws, rng):
    """Score-function gradient for the exact ordered sampling law; reward is set membership."""
    choices=torch.multinomial(q.detach().cpu().repeat_interleave(draws,0),3,replacement=False,
                              generator=rng).reshape(len(q),draws,3).to(q.device)
    remaining=q[:,None,:].expand(-1,draws,-1)
    logprob=q.new_zeros((len(q),draws))
    for rank in range(3):
        picked=choices[:,:,rank:rank+1]
        numerator=remaining.gather(-1,picked).squeeze(-1)
        logprob=logprob+numerator.clamp_min(1e-30).log()-remaining.sum(-1).clamp_min(1e-30).log()
        remaining=remaining.scatter(-1,picked,0.)
    reward=(choices==y[:,None,None]).any(-1).float()
    baseline=(reward.sum(1,keepdim=True)-reward)/(draws-1)
    return -((reward-baseline).detach()*logprob).mean(),reward.mean()


def data(root, project, archive, plan):
    sys.path.insert(0,str(root.resolve()))
    from prepare_data import clean
    path=project/"results/scale_data_manifest.json"
    if digest(path)!=plan["data_manifest_sha256"] or digest(archive)!=plan["official_massive_sha256"]:
        raise ValueError("Wrong training data")
    ids=load(path)["command_train_aligned_ids"]
    vocab=load(root/"data/vocab.json")
    index={c:i for i,c in enumerate(vocab)}
    texts={}
    with tarfile.open(archive) as tar:
        for lang,loc in LOCALES.items():
            with tar.extractfile(f"1.0/data/{loc}.jsonl") as stream:
                all_rows=[json.loads(line) for line in stream]
            rows={int(r["id"]):clean(r["utt"]) for r in all_rows if r["partition"]=="train"}
            texts[lang]=[rows[i] for i in ids]
    lex=Lexicon((root/"data/train.txt").read_text(),vocab)
    return texts,lex,index


def batches(texts,lex,index,plan,seed):
    rng=random.Random(202612041100+seed)
    langs=list(LOCALES)
    cumulative={l:list(accumulate(map(len,t))) for l,t in texts.items()}
    result=[]
    for _ in range(plan["steps"]):
        contexts,tags,targets,counts=[],[],[],[]
        for _ in range(plan["batch"]):
            l=rng.choice(langs)
            ends=cumulative[l]
            position=rng.randrange(ends[-1])
            i=bisect_right(ends,position)
            j=position-(ends[i-1] if i else 0)
            text=texts[l][i]
            prefix=text[:j]
            if j>=512:
                raise ValueError("Prefix exceeds model capacity")
            contexts.append(torch.tensor([0]+[index.get(c,1) for c in prefix]))
            targets.append(index.get(text[j],1))
            tags.append(LOCALE_IDS[l])
            counts.append(lex.prefix(prefix)[0])
        result.append((torch.nn.utils.rnn.pad_sequence(contexts,batch_first=True),
                       torch.tensor([len(c)-1 for c in contexts]),torch.tensor(tags),torch.tensor(targets),
                       torch.stack(counts)))
    return result


def logits_at_prefix(model,seq,pos,loc):
    base=model.base
    states=base.tok(seq)+base.pos(torch.arange(seq.shape[1],device=seq.device))+model.locale(loc[:,None])
    for layer in base.blocks:
        states=layer(states)
    last=states[torch.arange(len(seq),device=seq.device),pos]
    return base.head(base.ln(last))


def trial(args,plan,seed,arm,cases):
    directory=args.project/"checkpoints/scale_bandit"
    directory.mkdir(parents=True,exist_ok=True)
    report=args.project/f"results/scale/bandit_training_{arm}_{seed}.json"
    weights=directory/f"{arm}_{seed}.pt"
    proto=digest(args.project/"results/scale_bandit_protocol.json")
    if report.exists():
        record=load(report)
        if record["protocol_sha256"]!=proto or record["checkpoint_sha256"]!=digest(weights):
            raise ValueError("Completed trial fingerprint mismatch")
        return
    parent=args.project/f"checkpoints/scale/mixed_{seed}/{plan['parent_step']}.pt"
    if digest(parent)!=plan["parent_sha256"][str(seed)]:
        raise ValueError("Unexpected initial weights")
    model=load_locale_model(args.root,parent,args.device)
    initial=[p.detach().cpu().clone() for p in model.parameters()]
    opt=torch.optim.AdamW(model.parameters(),lr=plan["lr"],betas=tuple(plan["betas"]),
                          weight_decay=plan["weight_decay"],foreach=False)
    seq,pos,loc,_,_=cases[0]
    with torch.no_grad():
        seq,pos,loc=[t.to(args.device) for t in (seq,pos,loc)]
        full=model(seq,loc[:,None])
        ref=full[torch.arange(len(seq),device=args.device),pos]
        torch.testing.assert_close(logits_at_prefix(model,seq,pos,loc),ref,atol=2e-4,rtol=2e-4)
        del full,ref
    model.train()
    torch.manual_seed(seed+23000)
    if args.device=="mps":
        torch.mps.manual_seed(seed+23000)
    rng=torch.Generator().manual_seed(2026120400+seed)
    trace=[]
    for step,case in enumerate(cases,1):
        seq,pos,loc,y,ng=(x.to(args.device) for x in case)
        logits=logits_at_prefix(model,seq,pos,loc)
        ce=F.cross_entropy(logits,y)
        loss=ce
        if arm=="bandit":
            neural=F.pad(logits[:,2:].softmax(-1),(2,0))
            q=mix(ng,neural,plan["neural_weight"])
            pg,hit=reward_loss(q,y,plan["slates_per_prefix"],rng)
            loss=ce+plan["reward_weight"]*pg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),plan["clip"])
        opt.step()
        if step==1 or step%64==0:
            point=dict(step=step,cross_entropy=ce.item(),objective=loss.item())
            if arm=="bandit":
                point.update(sampled_hit=hit.item(),policy_loss=pg.item())
            if not all(math.isfinite(x) for x in point.values()):
                raise ValueError("Nonfinite training")
            trace.append(point)
            print(seed,arm,point,flush=True)
    changed=sum(not torch.equal(p.cpu(),q) for p,q in zip(model.parameters(),initial))
    if changed==0:
        raise ValueError("Post-training did not change model weights")
    atomic_save(weights,{k:v.cpu() for k,v in model.state_dict().items()},tensor=True)
    atomic_save(report,dict(seed=seed,arm=arm,steps=len(cases),contexts=len(cases)*plan["batch"],
                changed_parameter_tensors=changed,protocol_sha256=proto,
                parent_sha256=digest(parent),checkpoint_sha256=digest(weights),device=args.device,
                torch=str(torch.__version__),trace=trace))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","project","archive"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--device",choices=["mps","cpu"],default="mps")
    args=cli.parse_args()
    torch.set_num_threads(2)
    plan=load(args.project/"results/scale_bandit_protocol.json")
    texts,lex,index=data(args.root,args.project,args.archive,plan)
    for seed in plan["seeds"]:
        cases=batches(texts,lex,index,plan,seed)
        for arm in ("ce","bandit"):
            trial(args,plan,seed,arm,cases)
        del cases
