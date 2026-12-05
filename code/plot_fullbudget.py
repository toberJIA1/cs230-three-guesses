"""Draw aligned-text routing effects for each independently trained Transformer."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot(results, output):
    spec = json.loads((results / "fullbudget_eval_protocol.json").read_text())
    summary = json.loads((results / "fullbudget_eval_summary.json").read_text())
    seeds = spec["replica_seeds"]
    runs = [summary["historical_seed0"], *(summary["replicas"][str(s)] for s in seeds)]
    labels = ["Original (seed 0)", *(f"Replica {s}" for s in seeds)]
    metrics = [
        ("cascade_vs_ngram", "Likelihood gate versus 7-gram"),
        ("benefit_vs_cascade", "Gain router versus likelihood gate"),
    ]
    domains = [
        ("flores_devtest", "FLORES, ten languages", "#176861", "o", 0.12),
        ("english_typing", "English typing phrases", "#AB572D", "s", -0.12),
    ]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.25, 2.68))
    fig.subplots_adjust(left=0.155, right=0.982, bottom=0.29, top=0.80, wspace=0.23)
    for ax, (pair, title) in zip(axes, metrics):
        ax.axvline(0, color="#8A9397", ls=":", lw=0.8, zorder=1)
        ax.axhline(2.50, color="#CFD7D7", lw=0.8, zorder=1)
        for split, _, color, marker, offset in domains:
            for idx, run in enumerate(runs):
                row = run["evaluation"][split]["contrasts"][pair]
                value = row["fewer_misses_per_1000"]
                lower, upper = row["text_ci95"]
                ax.plot((lower, upper), (3-idx+offset,)*2, color=color, lw=1.2, zorder=2)
                ax.plot(value, 3-idx+offset, marker=marker, color=color, ms=5,
                        mfc="white" if idx == 0 else color, mew=1, zorder=3)
        ax.set_title(title, fontsize=9.4, fontweight="semibold", loc="left", pad=9)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#BCC4C5")
        ax.tick_params(axis="x", labelsize=8, length=2)
        ax.tick_params(axis="y", labelsize=8, length=0)
        ax.margins(x=0.07)
        ax.set_ylim(-0.42,3.45)
        ax.set_yticks((3,2,1,0), labels=labels)
    fig.text(0.57,0.12,"Fewer top-three misses per 1,000 characters",ha="center",fontsize=9)
    legend=[Line2D([],[],linestyle="none",marker=m,color=c,label=lab,markersize=5.2)
            for _,lab,c,m,_ in domains]
    fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(0.55,-0.014),ncol=2,
               frameon=False,fontsize=8,handletextpad=0.2,columnspacing=1.8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.results, args.output)
