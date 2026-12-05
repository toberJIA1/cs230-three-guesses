"""Plot how the effect of a supplied keyboard language changes with prefix length."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_figure(results, target):
    data=json.loads((results/"locale_eval_summary.json").read_text())["datasets"]
    splits=[("flores_devtest","FLORES","#226E66","o"),("massive","MASSIVE","#A3512B","s"),
            ("english_typing","English typing","#3F668B","^")]
    bins=[("bos","First character"),("early","Characters 2–5"),("later","Character 6 onward")]
    fig, axes=plt.subplots(1,3,figsize=(6.4,1.95),sharey=True)
    fig.subplots_adjust(left=.148,right=.975,top=.81,bottom=.29,wspace=.24)
    for ax,(band,label) in zip(axes,bins):
        ax.axvline(0,ls=":",color="#879499",lw=.85,zorder=1)
        for index,(split,_,color,marker) in enumerate(splits):
            v=data[split]["strata"][band]["contrasts"]["tagged_fixed_vs_untagged_fixed"]
            low, high=v["paired_text_ci95"]
            pos=2-index
            ax.plot((low,high),(pos,pos),color=color,lw=1.55,solid_capstyle="round")
            ax.plot(v["mean"],pos,marker=marker,color=color,ls="none",markersize=5)
        ax.set_ylim(-.46,2.46)
        ax.set_yticks((2,1,0),labels=[s[1] for s in splits])
        ax.margins(x=.11)
        ax.locator_params(axis="x",nbins=4)
        ax.set_title(label,fontsize=9,fontweight="semibold",loc="left",pad=6)
        ax.tick_params(axis="x",labelsize=8,length=2,color="#AAA")
        ax.tick_params(axis="y",labelsize=8,length=0)
        ax.spines[["left","right","top"]].set_visible(False)
        ax.spines["bottom"].set_color("#BBC6C7")
    fig.text(.56,.055,"Fewer misses per 1,000 targets in the stated position range",ha="center",fontsize=8.5)
    target.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(target)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",required=True,type=Path);p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    make_figure(args.results,args.output)
