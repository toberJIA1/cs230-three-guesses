"""Plot within-corpus English transfer effects from paired sentence-level counts.

From the repository root:
    python code/plot_transfer.py --results results --output report/transfer-plot.pdf
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def point(ax, entry, key, y, color, marker):
    value = entry[key]
    lo, hi = entry["ci95"]
    ax.errorbar(value, y, xerr=[[value-lo], [hi-value]], fmt=marker, color=color,
                markersize=4.8, elinewidth=1.1, capsize=2.2, capthick=1, zorder=3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    flores = json.loads((args.results / "evidence.json").read_text())["comparisons"]
    typing = json.loads((args.results / "typing_transfer.json").read_text())
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8.2, "axes.labelsize":8.2,
                         "xtick.labelsize":7.6, "ytick.labelsize":8.2, "pdf.fonttype":42})
    fig, axes = plt.subplots(2, 1, figsize=(5.35, 2.82), sharex=True,
                             gridspec_kw={"height_ratios":[3, 2]})
    fig.subplots_adjust(left=.245, right=.976, bottom=.165, top=.848, hspace=.66)
    navy, rust, ink = "#1B5775", "#AE4A25", "#233344"
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#D8DFE4", linewidth=.55)
        ax.axvline(0, color="#77838D", linewidth=.9)
        ax.set_xlim(-48, 38)
        ax.set_xticks([-40,-20,0,20])
        ax.tick_params(axis="both", length=0, labelcolor=ink, pad=4)
        for spine in ax.spines.values():
            spine.set_visible(False)
    ax, sub = axes
    ax.set_title("A   English benchmark", loc="left", fontweight="bold", color=ink, fontsize=8.6, pad=3)
    for y, method in enumerate(("cascade","fixed","transformer")):
        pair = method+"_vs_ngram"
        point(ax, flores[pair]["languages"]["en"], "fewer_fallbacks_per_1000", y+.14, navy, "o")
        point(ax, typing["overall"]["comparisons"][pair], "fewer_misses_per_1000", y-.14, rust, "s")
    ax.set_yticks(range(3), ["Gated cascade","Fixed mixture","Transformer"])
    ax.set_ylim(-.39,2.42)
    legend_handles = [
        plt.Line2D([],[],color=navy,marker="o",lw=1,ms=4.1,label="FLORES-200 devtest"),
        plt.Line2D([],[],color=rust,marker="s",lw=1,ms=4.1,label="York text-entry phrases"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(.55,.994), ncol=2,
               frameon=False, fontsize=7.8, handlelength=1.5, columnspacing=1.5)
    sub.set_title("B   Cascade on York phrases, by target position", loc="left",
                  fontweight="bold", color=ink, fontsize=8.6, pad=3)
    for y, name in enumerate(("word_continuation", "phrase_initial")):
        point(sub, typing["strata"][name]["comparisons"]["cascade_vs_ngram"],
              "fewer_misses_per_1000", y, rust, "s")
    sub.set_ylim(-.35,1.4)
    sub.set_yticks(range(2), ["Within a word","Phrase-initial"])
    sub.set_xlabel("Top-3 misses avoided per 1,000 targets relative to 7-gram", labelpad=4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, metadata={"Title":"English transfer and phrase-position effects",
                                       "Creator":"CS230 project"})
    plt.close(fig)


if __name__ == "__main__":
    main()
