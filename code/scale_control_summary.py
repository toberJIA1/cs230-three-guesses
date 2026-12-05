"""Matched two-by-two development check for web corpus and command-window fraction."""
import argparse
from pathlib import Path

import torch

from fullbudget_train import atomic_save
from locale_train import digest
from scale_eval import load


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project",type=Path,required=True)
    args=cli.parse_args()
    torch.set_num_threads(2)
    root=args.project/"results"
    data={}
    for study in ("scale","scale_control"):
        expected=digest(root/f"{study}_protocol.json")
        for arm in ("web","mixed"):
            runs=[]
            for seed in (17,29,43):
                r=load(root/study/f"dev_{arm}_{seed}_8655.json")
                if r["protocol_sha256"]!=expected or r["arm"]!=arm or r["seed"]!=seed or r["step"]!=8655:
                    raise ValueError("Unmatched trial")
                runs.append(r["datasets"])
            data[("fresh_" if study=="scale" else "orig_")+arm]=runs
    out=dict(stage="dev",step=8655,design_sha256=digest(root/"scale_corpus_control_design.json"),datasets={})
    for split in ("massive","flores"):
        reference=data["fresh_web"][0][split]
        ids=reference["ids"]
        langs=sorted(reference["rows"])
        length=torch.tensor([[x[0] for x in reference["rows"][l]] for l in langs],dtype=torch.float64)
        n=len(ids)
        draws=torch.randint(n,(2000,n),generator=torch.Generator().manual_seed(230))
        freq=torch.zeros(draws.shape,dtype=torch.float64)
        freq.scatter_add_(1,draws,torch.ones_like(draws,dtype=torch.float64))
        metrics,boot={},{}
        for name,group in data.items():
            if any(g[split]["ids"]!=ids for g in group):
                raise ValueError("Different text IDs")
            y=torch.tensor([[g[split]["rows"][l] for l in langs] for g in group],dtype=torch.float64)
            if (y[:,:,:,0]!=length).any():
                raise ValueError("Different target lengths")
            h=y[:,:,:,2].mean(0)
            metrics[name]=100*(h.sum(1)/length.sum(1)).mean().item()
            boot[name]=100*((freq@h.T)/(freq@length.T)).mean(1)
        contrasts={}
        for name,terms in {
            "fresh_minus_orig_web":{"fresh_web":1,"orig_web":-1},
            "fresh_minus_orig_mixed":{"fresh_mixed":1,"orig_mixed":-1},
            "interaction":{"fresh_mixed":1,"orig_mixed":-1,"fresh_web":-1,"orig_web":1}}.items():
            b=sum(boot[k]*v for k,v in terms.items())
            contrasts[name]=dict(pp=sum(metrics[k]*v for k,v in terms.items()),
                                 ci95=b.quantile(b.new_tensor([.025,.975])).tolist())
        out["datasets"][split]=dict(aligned_ids=n,positions=int(length.sum()),top3_percent=metrics,contrasts=contrasts)
    atomic_save(root/"scale/control_summary.json",out)


if __name__=="__main__":
    main()
