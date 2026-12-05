"""Summarize matched, equal-language rates and paired text-bootstrap intervals."""
import argparse
import json
from pathlib import Path

import torch

from fullbudget_train import atomic_save
from locale_train import digest


def load(path):
    return json.loads(path.read_text())


def summarize(project, stage, step):
    res=project/"results"
    folder=res/"scale"
    plan=load(res/"scale_protocol.json")
    phash=digest(res/"scale_protocol.json")
    groups={}
    for arm in ("parent","web","mixed","command_count"):
        seeds=plan["seeds"] if arm!="command_count" else [17]
        budget=step if arm in plan["arms"] else 0
        group=[]
        for seed in seeds:
            record=load(folder/f"{stage}_{arm}_{seed}_{budget}.json")
            if (record["protocol_sha256"]!=phash or record["stage"]!=stage or record["step"]!=budget or
                    record["seed"]!=seed or record["arm"]!=arm):
                raise ValueError("Unmatched evaluation record")
            group.append(record["datasets"])
        groups[arm]=group
    result=dict(protocol_sha256=phash,stage=stage,additional_steps=step,seeds=plan["seeds"],datasets={})
    for split,reference in groups["parent"][0].items():
        ids=reference["ids"]
        langs=sorted(reference["rows"])
        lengths=torch.tensor([[row[0] for row in reference["rows"][lang]] for lang in langs],dtype=torch.float64)
        draws=torch.randint(len(ids),(2000,len(ids)),generator=torch.Generator().manual_seed(230))
        freq=torch.zeros(draws.shape,dtype=torch.float64)
        freq.scatter_add_(1,draws,torch.ones_like(draws,dtype=torch.float64))
        denominators=freq @ lengths.T
        metrics,boot={},{}
        for arm,runs in groups.items():
            if any(r[split]["ids"]!=ids or sorted(r[split]["rows"])!=langs for r in runs):
                raise ValueError("Source alignment mismatch")
            rows=torch.tensor([[r[split]["rows"][lang] for lang in langs] for r in runs],dtype=torch.float64)
            if (rows[:,:,:,0]!=lengths).any() or (rows[:,:,:,1]>rows[:,:,:,2]).any() or (rows[:,:,:,2]>lengths).any():
                raise ValueError("Row counts disagree")
            one=100*rows[:,:,:,1].sum(2)/lengths.sum(1)
            three=100*rows[:,:,:,2].sum(2)/lengths.sum(1)
            first=100*rows[:,:,:,3].mean((1,2))
            hits=rows[:,:,:,2].mean(0)
            boot[arm]=100*((freq @ hits.T)/denominators).mean(1)
            metrics[arm]=dict(top3_percent=float(three.mean()),top1_percent=float(one.mean()),
                first_top3_percent=float(first.mean()),top3_by_seed=three.mean(1).tolist(),
                top3_by_language=dict(zip(langs,three.mean(0).tolist())))
        contrasts={}
        for a,b in (("mixed","web"),("mixed","parent"),("web","parent"),("mixed","command_count")):
            delta=boot[a]-boot[b]
            contrasts[a+"_minus_"+b]=dict(percentage_points=metrics[a]["top3_percent"]-metrics[b]["top3_percent"],
                ci95=delta.quantile(delta.new_tensor([.025,.975])).tolist())
        result["datasets"][split]=dict(aligned_ids=len(ids),character_positions=int(lengths.sum()),
            metrics=metrics,contrasts=contrasts)
    atomic_save(folder/f"{stage}_summary_{step}.json",result)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project",type=Path,required=True)
    cli.add_argument("--stage",choices=("dev","test"),required=True)
    cli.add_argument("--step",type=int,required=True)
    a=cli.parse_args()
    torch.set_num_threads(2)
    print({k:v["contrasts"]["mixed_minus_web"] for k,v in summarize(a.project,a.stage,a.step)["datasets"].items()})
