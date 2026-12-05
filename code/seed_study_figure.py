"""Plot the recorded training losses and paired results for the seed study."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    result = json.loads((args.results / "seed_study_summary.json").read_text())
    calibrations = json.loads((args.results / "seed_study_calibration_summary.json").read_text())["per_seed"]
    plt.rcParams["pdf.fonttype"] = 42
    colors = ("#1C645E", "#9D5A24", "#3D5D8C")
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.4, 2.5))
    fig.subplots_adjust(left=0.09, bottom=0.21, top=0.86, right=0.985, wspace=0.40)
    methods = ("transformer", "fixed", "cascade")
    for j, (seed, val) in enumerate(result["per_seed"].items()):
        log = json.loads((args.results / f"seed_study_training_{seed}.json").read_text())
        rows = log["measurements"]
        left.plot(
            [r["sampled_targets"] / 1e6 for r in rows],
            [r["train_ce"] for r in rows],
            color=colors[j],
            label=seed,
            alpha=0.88,
            linewidth=1.4,
        )
        calibration = calibrations[seed]
        chosen = f"weight_{calibration['weight']:g}"
        errors = [100 * val["methods"][m]["macro_top3_error"] for m in methods]
        errors.append(100 * calibration["evaluation"]["flores_devtest"]["methods"][chosen]["macro_top3_error"])
        right.plot(
            [i + (j - 1) * 0.07 for i in range(4)],
            errors,
            color=colors[j],
            alpha=0.85,
            linewidth=1,
            marker=("o", "s", "^")[j],
            markersize=3.5,
        )
    baseline = 100 * next(iter(result["per_seed"].values()))["methods"]["ngram"]["macro_top3_error"]
    right.axhline(
        baseline, linestyle=(0, (3, 2)), color="#444444", linewidth=1, label="Count model"
    )
    right.legend(fontsize=7, frameon=False, loc="best")
    left.set(
        title="From-scratch learning curves",
        xlabel="Sampled training targets (millions)",
        ylabel="Training batch loss (nats)",
    )
    right.set(title="FLORES devtest by training seed", ylabel="Macro top-3 error (%)", xlim=(-0.25, 3.25))
    right.set_xticks(range(4), ("Transformer", "Fixed\n0.75", "Cascade", "Dev-refit\nmixture"))
    left.legend(title="Seed", fontsize=7, title_fontsize=7, frameon=False, loc="upper right")
    left.yaxis.set_major_locator(MaxNLocator(nbins=4))
    right.yaxis.set_major_locator(MaxNLocator(nbins=5))
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DDE3E1", linewidth=0.55)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#77847F")
        ax.tick_params(length=2, labelsize=7.5)
        ax.title.set_fontsize(9)
        ax.xaxis.label.set_fontsize(8)
        ax.yaxis.label.set_fontsize(8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        args.output,
        metadata={"Title": "Independent from-scratch training and frozen mixture policy outcomes"},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
