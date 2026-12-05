"""Measure the frozen gate over thresholds; render the dev error/latency trade-off.

Examples:
  python code/latency_curve.py measure --root /path/to/milestone/code --results results
  python code/latency_curve.py plot --results results --output report/latency-curve.pdf
Measurement needs the same PyTorch runtime and native compiler as replay.py.
Rendering uses Matplotlib and can be run separately.
"""
import argparse
import json
from pathlib import Path
import platform
import random
import sys
import time


THRESHOLDS = (0.0, 0.55, 0.60, 0.65, 0.70, 0.75, 0.85, 1.0)


def measure(root, results):
    import torch
    from hybrid import read_split, write_json
    from replay import Predictor, percentiles

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        reference = json.loads((results / "replay.json").read_text())
        frozen = json.loads((results / "hybrid_frozen.json").read_text())
        selection = json.loads((results / "hybrid_dev_selection.json").read_text())
        selected = frozen["threshold"]
        predictor = Predictor(root, frozen.copy())
        dev = read_split(root, "dev")
        warmup = dev["en"][reference["warmup_id"]]
        for threshold in THRESHOLDS:
            predictor.frozen["threshold"] = threshold
            for i in range(min(90, len(warmup))):
                predictor.predict("cascade", warmup[:i])

        rng = random.Random(23004)
        cases = [(lang, i) for lang in reference["languages"] for i in reference["timed_ids"]]
        rng.shuffle(cases)
        times = {t: [] for t in THRESHOLDS}
        totals = {t: [0, 0] for t in THRESHOLDS}
        for lang, i in cases:
            s = dev[lang][i]
            order = list(THRESHOLDS)
            rng.shuffle(order)
            for threshold in order:
                predictor.frozen["threshold"] = threshold
                for k, target in enumerate(s):
                    prefix = s[:k]
                    t0 = time.perf_counter_ns()
                    guesses, _, called = predictor.predict("cascade", prefix)
                    elapsed = time.perf_counter_ns() - t0
                    times[threshold].append(elapsed)
                    totals[threshold][0] += int(called)
                    totals[threshold][1] += int(target in guesses)
        ref = reference["methods"]["cascade"]
        assert totals[selected] == [ref["calls"], ref["top3_hits"]]
        assert all(len(x) == ref["positions"] for x in times.values())
        curves = []
        for threshold in THRESHOLDS:
            choice = selection[f"cascade_{threshold:g}"]
            calls, hits = totals[threshold]
            curves.append({"threshold": threshold, **percentiles(times[threshold]),
                           "positions": len(times[threshold]), "calls": calls, "top3_hits": hits,
                           "selection_macro_top3_error": choice["macro_top3_error"],
                           "selection_macro_neural_call_rate": choice["macro_neural_call_rate"]})
        write_json(results / "latency_curve.json", {
            "selection_split": frozen["selection_split"],
            "protocol": reference["protocol"], "quantile": "Pooled keystrokes, nearest-rank.",
            "sampling": "replay.json's warmup and timed sentence IDs. Cases and threshold order shuffled with seed 23004.",
            "platform": platform.platform(), "python": sys.version.split()[0],
            "torch": str(torch.__version__), "latency_split": "FLORES-200 dev",
            "warmup_id": reference["warmup_id"], "timed_ids": reference["timed_ids"],
            "languages": reference["languages"], "selected_threshold": selected,
            "matched_reference_counts_at_selected_threshold": True, "curve": curves,
        })


def plot(results, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    data = json.loads((results / "latency_curve.json").read_text())
    points = data["curve"]
    chosen = next(p for p in points if p["threshold"] == data["selected_threshold"])
    x = [100 * p["selection_macro_top3_error"] for p in points]
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(4.9, 2.35))
    for field, label, color, marker in [("p95_ms", "95th percentile", "#5A4994", "s"),
                                        ("p50_ms", "Median", "#08766E", "o")]:
        ax.plot(x, [p[field] for p in points], marker=marker, color=color, ms=3.5, lw=1.25, label=label)
        ax.scatter(100 * chosen["selection_macro_top3_error"], chosen[field], marker=marker,
                   s=56, edgecolor=color, facecolor="white", zorder=4, linewidth=1.6)
    ax.annotate(r"Selected $\tau=0.65$", (100 * chosen["selection_macro_top3_error"], chosen["p50_ms"]),
                xytext=(22, 14), textcoords="offset points", fontsize=7.2, color="#1C403C",
                arrowprops={"arrowstyle": "-", "color": "#46635F", "lw": 0.7})
    ax.set_xlabel("Macro top-3 error on dev selection (%)")
    ax.set_ylabel("Candidate latency (ms)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#D8DADD", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, fontsize=7.6)
    fig.tight_layout(pad=0.45)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--root", required=True, type=Path)
    m.add_argument("--results", required=True, type=Path)
    p = sub.add_parser("plot")
    p.add_argument("--results", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    if args.action == "measure":
        measure(args.root, args.results)
    else:
        plot(args.results, args.output)
