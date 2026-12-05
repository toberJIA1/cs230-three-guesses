"""Audit matched test contrasts by English command similarity to the retained training data."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import tarfile

import torch

from fullbudget_train import atomic_save
from locale_train import digest
from prepare_massive import SOURCE_SHA256
from scale_data import key


def grams(s):
    padded="^"+key(s)+"$"
    return {padded[i:i+4] for i in range(len(padded)-3)} or {padded}


def partition(train, texts):
    inverted=defaultdict(list)
    sizes=[]
    for i,s in enumerate(train):
        g=grams(s)
        sizes.append(len(g))
        for term in g:
            inverted[term].append(i)
    flags=[]
    for s in texts:
        g=grams(s)
        overlap=defaultdict(int)
        for term in g:
            for i in inverted[term]:
                overlap[i]+=1
        # Jaccard >= 3/5 iff 8 times the intersection is >= 3 times the sum of set sizes.
        flags.append(any(8*b>=3*(len(g)+sizes[i]) for i,b in overlap.items()))
    return flags


def main():
    c=argparse.ArgumentParser(description=__doc__)
    for k in ("project","root","archive"):
        c.add_argument("--"+k,type=Path,required=True)
    c.add_argument("--step",type=int,required=True)
    args=c.parse_args()
    torch.set_num_threads(2)
    p=args.project/"results"
    plan=json.loads((p/"scale_novelty_protocol.json").read_text())
    if plan["threshold"]!=.6 or digest(args.archive)!=SOURCE_SHA256:
        raise ValueError("Changed diagnostic inputs")
    manifest=json.loads((p/"scale_data_manifest.json").read_text())
    sys.path.insert(0,str(args.root.resolve()))
    from prepare_data import clean
    with tarfile.open(args.archive) as tar,tar.extractfile("1.0/data/en-US.jsonl") as f:
        raw=[json.loads(r) for r in f]
    rows={int(r["id"]):(r["partition"],clean(r["utt"])) for r in raw}
    train=[rows[i][1] for i in manifest["command_train_aligned_ids"]]
    assert all(rows[i][0]=="train" for i in manifest["command_train_aligned_ids"])
    folder=p/"scale"
    groups={}
    ids=None
    for arm in ("web","mixed"):
        groups[arm]=[]
        for seed in (17,29,43):
            z=json.loads((folder/f"test_{arm}_{seed}_{args.step}.json").read_text())["datasets"]["massive"]
            if ids is None:
                ids=z["ids"]
            if z["ids"]!=ids or not all(rows[i][0]=="test" for i in ids):
                raise ValueError("Command IDs differ")
            groups[arm].append(torch.tensor([z["rows"][lang] for lang in sorted(z["rows"])],dtype=torch.float64))
    flag=torch.tensor(partition(train,[rows[i][1] for i in ids]))
    output={"protocol_sha256":digest(p/"scale_novelty_protocol.json"),"common_additional_steps":args.step,"strata":{}}
    for high in (False,True):
        mask=flag==high
        n=int(mask.sum())
        if n==0:
            raise ValueError("Empty overlap group")
        draws=torch.randint(n,(2000,n),generator=torch.Generator().manual_seed(230))
        freq=torch.zeros(draws.shape,dtype=torch.float64)
        freq.scatter_add_(1,draws,torch.ones_like(draws,dtype=torch.float64))
        rates,boot={},{}
        for arm,samples in groups.items():
            mean=torch.stack(samples).mean(0)[:,mask,:]
            lengths,hits=mean[:,:,0],mean[:,:,2]
            rates[arm]=100*(hits.sum(1)/lengths.sum(1)).mean().item()
            boot[arm]=100*((freq@hits.T)/(freq@lengths.T)).mean(1)
        delta=boot['mixed']-boot['web']
        output["strata"]["higher" if high else "lower"]=dict(aligned_ids=n,top3_percent=rates,
            mixed_minus_web_pp=rates["mixed"]-rates["web"],ci95=delta.quantile(delta.new_tensor([.025,.975])).tolist())
    atomic_save(folder/"test_template_overlap.json",output)


if __name__=="__main__":
    main()
