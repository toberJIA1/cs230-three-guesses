"""Audit the final counts, bootstrap aligned translations, and plot language effects.

Usage: python aggregate.py --project /path/to/cs230_final
Requires NumPy and Matplotlib. Rerun after the optional replay.json is ready.
"""
import argparse
import json
from pathlib import Path

import numpy as np


LANG_NAMES = {"ar": "Arabic", "de": "German", "en": "English", "es": "Spanish",
              "fr": "French", "hi": "Hindi", "ja": "Japanese", "ko": "Korean",
              "ru": "Russian", "zh-Hans": "Chinese"}
PAIRS = (("cascade", "ngram"), ("fixed", "ngram"), ("learned", "ngram"),
         ("cascade", "learned"), ("cascade", "fixed"), ("learned", "fixed"),
         ("transformer", "ngram"), ("ce_rank", "ce"))
SEED, REPLICATES = 230, 2000


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(rows):
    n, h1, h3, calls = map(int, rows.sum(axis=0))
    assert 0 < n and 0 <= h1 <= h3 <= n and 0 <= calls <= n
    return {"n": n, "hits1": h1, "hits3": h3, "misses1": n - h1, "misses3": n - h3,
            "calls": calls, "top1_error": 1 - h1/n, "top3_error": 1 - h3/n,
            "neural_call_rate": calls/n}


def effect(value, estimates):
    return {"fewer_fallbacks_per_1000": float(value),
            "ci95": np.quantile(estimates, [0.025, 0.975]).tolist()}


def interval_tables(rows, languages):
    # One bootstrap draw resamples aligned sentence IDs across all 10 languages.
    lengths = np.stack([rows["ngram"][lang][:, 0] for lang in languages])
    m = lengths.shape[1]
    rng = np.random.default_rng(SEED)
    draws = rng.integers(m, size=(REPLICATES, m))
    multiplicities = np.stack([np.bincount(ids, minlength=m) for ids in draws]).astype(float)
    denominator = multiplicities @ lengths.T
    table = {}
    for left, right in PAIRS:
        gains = np.stack([rows[left][lang][:, 2] - rows[right][lang][:, 2] for lang in languages])
        per_lang = 1000 * gains.sum(axis=1) / lengths.sum(axis=1)
        samples = 1000 * (multiplicities @ gains.T) / denominator
        table[f"{left}_vs_{right}"] = {
            "macro": effect(per_lang.mean(), samples.mean(axis=1)),
            "languages": {lang: effect(per_lang[i], samples[:, i]) for i, lang in enumerate(languages)},
        }
    return table


def plot(project, comparisons):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6, 2.7))
    fig.subplots_adjust(left=0.107, right=0.987, bottom=0.248, top=0.855)
    languages = sorted(LANG_NAMES, key=lambda lang: comparisons["cascade_vs_ngram"]["languages"][lang]["fewer_fallbacks_per_1000"])
    for pair, label, color, marker, shift in (
        ("fixed_vs_ngram", "Always-on fixed mixture", "#164b77", "o", -0.11),
        ("cascade_vs_ngram", "Selective cascade", "#ab4d0b", "s", 0.11),
    ):
        data = comparisons[pair]["languages"]
        values = np.array([data[lang]["fewer_fallbacks_per_1000"] for lang in languages])
        lo, hi = np.array([data[lang]["ci95"] for lang in languages]).T
        ax.errorbar(np.arange(len(languages)) + shift, values,
                    yerr=[values - lo, hi - values], fmt=marker, color=color,
                    markersize=4, elinewidth=1.0, capsize=2, label=label, zorder=3)
    ax.set_xticks(range(len(languages)), [LANG_NAMES[x] for x in languages], rotation=28, ha="right")
    ax.set_xlim(-0.55, len(languages) - 0.45)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Fewer top-3 misses\nper 1,000 characters")
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.grid(True, color="#e2e6ea", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#8a929a")
        ax.spines[spine].set_linewidth(0.6)
    ax.tick_params(length=2.6, color="#8a929a")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0, ncol=2,
              frameon=False, columnspacing=1.2, handlelength=1.2)
    location = project / "report/language-plot.pdf"
    location.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(location)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    project, results = args.project, args.project / "results"
    hybrid = read(results / "hybrid_devtest.json")
    base = read(results / "finetune_devtest.json")
    hybrid_rows = read(results / "hybrid_devtest_sentences.json")
    assert hybrid_rows["columns"] == ["n", "top1_hits", "top3_hits", "calls"]
    rows = {name: {lang: np.asarray(items, dtype=np.int64) for lang, items in languages.items()}
            for name, languages in hybrid_rows["rows"].items()}
    base_rows = read(results / base["sentence_count_file"])
    for name in ("lstm", "ce", "ce_rank"):
        rows[name] = {}
        for lang, items in base_rows[name].items():
            array = np.asarray(items, dtype=np.int64)
            rows[name][lang] = np.column_stack((array, array[:, 0]))

    languages = sorted(LANG_NAMES)
    replay_file = results / "replay.json"
    replay = read(replay_file) if replay_file.exists() else {}
    methods = {}
    for name, by_lang in rows.items():
        assert sorted(by_lang) == languages
        stats = {}
        for lang, arr in by_lang.items():
            assert arr.shape == (1012, 4)
            assert np.array_equal(arr[:, 0], rows["ngram"][lang][:, 0])
            assert np.all((0 <= arr[:, 1]) & (arr[:, 1] <= arr[:, 2]) & (arr[:, 2] <= arr[:, 0]))
            assert np.all((0 <= arr[:, 3]) & (arr[:, 3] <= arr[:, 0]))
            stats[lang] = summarize(arr)
        full = summarize(np.concatenate(list(by_lang.values())))
        macro = {"macro_" + k: float(np.mean([v[k] for v in stats.values()]))
                 for k in ("top1_error", "top3_error", "neural_call_rate")}
        if name in hybrid:
            for k, v in macro.items():
                assert abs(hybrid[name][k] - v) < 1e-12
        else:
            for k in ("top1", "top3"):
                assert abs(base["models"][name]["macro_"+k+"_err"] - macro["macro_"+k+"_error"]) < 1e-12
        methods[name] = dict(macro, languages=stats, pooled=full,
                             latency=replay.get("methods", {}).get(name))

    comparisons = interval_tables(rows, languages)
    for pair, by_level in comparisons.items():
        left, right = pair.split("_vs_")
        expected = 1000 * (methods[right]["macro_top3_error"] - methods[left]["macro_top3_error"])
        assert abs(expected - by_level["macro"]["fewer_fallbacks_per_1000"]) < 1e-9
    select = read(results / "hybrid_dev_selection.json")
    frozen = read(results / "hybrid_frozen.json")
    curve = [{"threshold": t, **{k: v for k, v in select[f"cascade_{t:g}"].items() if k.startswith("macro_")}}
             for t in frozen["threshold_grid"]]
    transformer_crosscheck = {}
    for lang in languages:
        mps = np.asarray(base_rows["transformer"][lang], dtype=np.int64)
        cpu = rows["transformer"][lang][:, :3]
        assert np.array_equal(cpu[:, 0], mps[:, 0])
        transformer_crosscheck[lang] = {"top1_hit_delta_hybrid_minus_finetune": int((cpu[:, 1] - mps[:, 1]).sum()),
                                        "top3_hit_delta_hybrid_minus_finetune": int((cpu[:, 2] - mps[:, 2]).sum())}
    evidence = {
        "split": "FLORES-200 devtest", "language_names": LANG_NAMES,
        "n_aligned_sentence_ids": 1012, "n_texts": 1012 * len(languages), "n_character_positions": methods["ngram"]["pooled"]["n"],
        "effect": "Positive = left method makes fewer top-3 misses per 1,000 character positions than right. A miss implies one fallback only under the specified three-choice interface.",
        "averaging": "Character-level ratio within each language; unweighted mean across languages.",
        "bootstrap": {"replicates": REPLICATES, "seed": SEED, "ci": "paired percentile, marginal 95%, numpy linear quantiles",
                      "resampling_unit": "original sentence ID, sampled with replacement across both arms and all 10 translations in each draw"},
        "methods": methods, "comparisons": comparisons, "frozen": frozen, "dev_selection_curve": curve,
        "latency_protocol": {k: v for k, v in replay.items() if k != "methods"} or None,
        "transformer_evaluation_backend_crosscheck": transformer_crosscheck,
    }
    path = results / "evidence.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(evidence, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)
    plot(project, comparisons)
    print("Verified", evidence["n_character_positions"], "character positions across", len(methods), "methods.")
    for name, comparison in comparisons.items():
        print(name, comparison["macro"])


if __name__ == "__main__":
    main()
