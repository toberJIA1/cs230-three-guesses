"""Measure the incremental value of the simulated reward on disjoint development IDs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import torch

from fullbudget_train import atomic_save
from hybrid import Lexicon,read_split,write_json
from locale_model import load_locale_model
from locale_train import digest
from prepare_massive import LOCALES
from scale_data import key
from scale_eval import load,score


def prepare(args,train,plan):
    sys.path.insert(0,str(args.root.resolve()))
    from prepare_data import clean
    if digest(args.archive)!=plan["official_massive_sha256"]:
        raise ValueError("Wrong MASSIVE version")
    all_rows={}
    with tarfile.open(args.archive) as archive:
        for lang,loc in LOCALES.items():
            with archive.extractfile(f"1.0/data/{loc}.jsonl") as f:
                data=[json.loads(line) for line in f]
            all_rows[lang]={int(r["id"]): clean(r["utt"]) for r in data if r["partition"]=="dev"}
    prior=load(args.project/"results/scale/dev_parent_17_0.json")["datasets"]["massive"]["ids"]
    if len(set(prior))!=256:
        raise ValueError("Earlier development ID count changed")
    old={key(s) for s in train.splitlines()}
    seen={l:{key(r[i]) for i in prior} for l,r in all_rows.items()}
    available=set(all_rows["en"])-set(prior)
    eligible=[i for i in available if all(r[i] and key(r[i]) not in old and key(r[i]) not in seen[l]
                                          for l,r in all_rows.items())]
    ids=sorted(sorted(eligible,key=lambda i:hashlib.sha256(f"cs230-bandit-check:{i}".encode()).digest())[:512])
    if len(ids)!=512:
        raise ValueError("Wrong confirmation sample size")
    ft=read_split(args.root,"dev")
    fids=[i for i in range(len(ft["en"])) if i%5 in (3,4)]
    return {"massive":(ids,{l:[r[i] for i in ids] for l,r in all_rows.items()}),
            "flores":(fids,{l:[r[i] for i in fids] for l,r in ft.items()})},len(eligible)


def summarize(rows):
    ref=rows["parent"][0]
    summary={}
    for split in ref:
        ids=ref[split]["ids"]
        langs=sorted(ref[split]["rows"])
        n=len(ids)
        draws=torch.randint(n,(2000,n),generator=torch.Generator().manual_seed(230))
        freq=torch.zeros(draws.shape,dtype=torch.float64)
        freq.scatter_add_(1,draws,torch.ones_like(draws,dtype=torch.float64))
        length=torch.tensor([[r[0] for r in ref[split]["rows"][l]] for l in langs],dtype=torch.float64)
        denom=freq@length.T
        rates,b={},{}
        for arm,group in rows.items():
            if any(g[split]["ids"]!=ids for g in group):
                raise ValueError("Alignment mismatch")
            y=torch.tensor([[g[split]["rows"][l] for l in langs] for g in group],dtype=torch.float64)
            if (y[:,:,:,0]!=length).any():
                raise ValueError("Different numbers of characters")
            h=y[:,:,:,2].mean(0)
            per_seed=100*(y[:,:,:,2].sum(2)/length.sum(1)).mean(1)
            rates[arm]=dict(top3_percent=float(per_seed.mean()),top3_by_seed=per_seed.tolist(),
                top1_percent=float(100*(y[:,:,:,1].sum(2)/length.sum(1)).mean()),
                first_top3_percent=float(100*y[:,:,:,3].mean()))
            b[arm]=100*((freq@h.T)/denom).mean(1)
        contrasts={}
        for a,control in (("bandit","ce"),("ce","parent"),("bandit","parent")):
            delta=b[a]-b[control]
            effect=rates[a]["top3_percent"]-rates[control]["top3_percent"]
            contrasts[a+"_minus_"+control]=dict(pp=effect,
                ci95=delta.quantile(delta.new_tensor([.025,.975])).tolist(),
                by_seed=[x-z for x,z in zip(rates[a]["top3_by_seed"],rates[control]["top3_by_seed"])])
        summary[split]=dict(aligned_ids=n,positions=int(length.sum()),metrics=rates,contrasts=contrasts)
    return summary


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","project","archive"):
        cli.add_argument("--"+name,type=Path,required=True)
    a=cli.parse_args()
    torch.set_num_threads(3)
    res=a.project/"results"
    folder=res/"scale"
    proto=res/"scale_bandit_protocol.json"
    plan=load(proto)
    train=(a.root/"data/train.txt").read_text()
    vocab=load(a.root/"data/vocab.json")
    index={c:i for i,c in enumerate(vocab)}
    lex=Lexicon(train,vocab)
    views,eligible=prepare(a,train,plan)
    groups={}
    for arm in ("parent","ce","bandit"):
        groups[arm]=[]
        for seed in plan["seeds"]:
            if arm=="parent":
                ck=a.project/f"checkpoints/scale/mixed_{seed}/{plan['parent_step']}.pt"
                expected=plan["parent_sha256"][str(seed)]
            else:
                ck=a.project/f"checkpoints/scale_bandit/{arm}_{seed}.pt"
                record=load(folder/f"bandit_training_{arm}_{seed}.json")
                if record["protocol_sha256"]!=digest(proto) or record["steps"]!=plan["steps"]:
                    raise ValueError("Wrong training provenance")
                expected=record["checkpoint_sha256"]
            if digest(ck)!=expected:
                raise ValueError("Model hash mismatch")
            cached=folder/f"bandit_rows_{arm}_{seed}.json"
            if cached.exists():
                record=load(cached)
                if record["checkpoint_sha256"]!=expected or record["protocol_sha256"]!=digest(proto):
                    raise ValueError("Stale evaluation")
                result=record["datasets"]
            else:
                model=load_locale_model(a.root,ck)
                result={}
                for split,(ids,texts) in views.items():
                    rows={l:score(lines,l,lex,vocab,index,model) for l,lines in texts.items()}
                    if arm=="parent" and split=="flores":
                        prev=load(folder/f"dev_mixed_{seed}_{plan['parent_step']}.json")["datasets"]["flores"]
                        if prev["ids"]!=ids or prev["rows"]!=rows:
                            raise ValueError("Reference failed to reproduce archived per-ID counts")
                    result[split]=dict(ids=ids,rows=rows)
                write_json(cached,dict(checkpoint_sha256=expected,protocol_sha256=digest(proto),datasets=result))
            groups[arm].append(result)
            print(arm,seed,flush=True)
    out=dict(protocol_sha256=digest(proto),massive_eligible_ids_after_filter=eligible,
             datasets=summarize(groups))
    atomic_save(folder/"bandit_summary.json",out)


if __name__=="__main__":
    main()
