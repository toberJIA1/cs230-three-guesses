"""Draw the selective predictor and a recorded sequence of deferred cache updates."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--results", type=Path, default=root / "results")
    parser.add_argument("--output", type=Path, default=root / "report/routing-architecture.pdf")
    args = parser.parse_args()
    cfg = json.loads((args.results / "hybrid_frozen.json").read_text())
    examples = json.loads((args.results / "everyday_final.json").read_text())["languages"]["en"]["examples"]
    positions = next(e["positions"] for e in examples if e["message"] == "Can I have some water?")
    first = next(i for i in range(1, len(positions)-3)
                 if [p["cascade_called_neural"] for p in positions[i:i+4]] == [True, False, False, True])
    trace = positions[first:first+4]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(6.15, 2.12))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")
    ink, muted, teal, blue = "#1b3342", "#50616a", "#06685e", "#214f82"
    def box(x, y, w, h, label, face, edge, size=8):
        ax.add_patch(FancyBboxPatch((x, y),w,h,boxstyle="round,pad=0.25,rounding_size=1.2",
                                    lw=.8, ec=edge, fc=face))
        ax.text(x+w/2, y+h/2, label, va="center", ha="center", color=ink, fontsize=size, linespacing=1.15)
    def arrow(x0,y0,x1,y1):
        ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle="-|>",lw=.85,mutation_scale=8,
                                     shrinkA=0,shrinkB=0,color=muted))
    cutoff = cfg["threshold"]
    box(1,54,20,23,"Typed prefix\n7-gram + word prefix","#eff5f6","#8aa6ad")
    box(28,54,23,23,"Four count features\nlearned weight $g$","#eef2fa","#8b9cb2")
    arrow(21.4,65.5,27.3,65.5)
    ax.plot([51.4,54,54],[65.5,65.5,84],color=muted,lw=.85)
    ax.plot([54,54],[65.5,50],color=muted,lw=.85)
    arrow(54,84,58.5,84)
    arrow(54,50,58.5,50)
    box(59.2,73.3,39.8,21.5, f"$g < {cutoff:g}$    Return count top three",
        "#eef8f3",teal)
    box(59.2,36.5,39.8,26.5, f"$g \\geq {cutoff:g}$    Update attention cache\nReturn top three from mixture",
        "#edf3fa",blue,7.9)
    ax.text(1,38,"In the recorded water request",va="center",color=ink,weight="bold",fontsize=8.2)
    ax.plot([1,99],[31,31],color="#c6d3d7",lw=.7)
    # Trace annotations show inputs observed since the previous neural call.
    starts = (1,26,48.5,70)
    labels = [trace[0]["prefix"]] + [("+ space" if r["prefix"][-1] == " " else "+ "+r["prefix"][-1])
                                   for r in trace[1:]]
    for i,(x,label,r) in enumerate(zip(starts,labels,trace)):
        called = r["cascade_called_neural"]
        ax.text(x,24,label,va="center",color=ink,fontsize=8.3,family="DejaVu Sans Mono")
        if i==0: sub = "Cache through a"
        elif i==len(trace)-1: sub = "Process v, e and space"
        else: sub = "Defer neural update"
        ax.text(x,12,sub,va="center",color=blue if called else teal,fontsize=7.7)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output,facecolor="white",metadata={"Title":"Selective routing and exact cache catch-up"})
    plt.close(fig)


if __name__ == "__main__":
    main()
