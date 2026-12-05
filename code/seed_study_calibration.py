"""Dev-only interpolation-weight recalibration for the fixed-budget seed study.

This diagnostic was specified after seeing seed 17's frozen-weight results.
For each seed, save the selected weight before evaluating either benchmark.
The same five-point grid and selection sentence IDs were used for the main study.
"""

import argparse
from pathlib import Path

import torch

from hybrid import (
    Lexicon,
    WEIGHTS,
    counts,
    mix,
    read_split,
    record,
    run_batches,
    summaries,
    write_json,
)
from seed_study import SEEDS, confirm, load, make_model, sha
from typing_transfer import SOURCE, verified_bytes


@torch.inference_mode()
def score(corpus, selected_ids, weights, model, lex, index):
    """Return per-sentence counts for the requested constant mixture weights."""
    tables = {}
    for lang, lines in corpus.items():
        ids = selected_ids if selected_ids is not None else list(range(len(lines)))
        for group, lengths, y, lexical, neural, _ in run_batches(
            lines, ids, lex, model, index, "cpu", 8
        ):
            methods = {}
            for w in weights:
                distribution = lexical if w == 0 else neural if w == 1 else mix(lexical, neural, w)
                methods[f"weight_{w:g}"] = (counts(distribution, y), int(w > 0))
            record(group, lengths, methods, tables, lang)
    return tables


def compare(tables, selected, seed):
    """Percentile CI over phrases or globally aligned FLORES IDs; condition on model."""
    cols = {}
    for name, w in (("refit", selected), ("frozen", 0.75), ("count", 0.0)):
        lang_tables = tables[f"weight_{w:g}"]
        cols[name] = torch.tensor(
            [
                [per_lang[i] for i in sorted(per_lang)]
                for lang, per_lang in sorted(lang_tables.items())
            ],
            dtype=torch.float64,
        )
    lengths = cols["refit"][:, :, 0]
    n = lengths.shape[1]
    draws = torch.randint(n, (2000, n), generator=torch.Generator().manual_seed(seed))
    weights = torch.zeros((2000, n), dtype=torch.float64)
    weights.scatter_add_(1, draws, torch.ones(draws.shape, dtype=torch.float64))
    margins = {}
    for right in ("count", "frozen"):
        gain = cols["refit"][:, :, 2] - cols[right][:, :, 2]
        point = (1000 * gain.sum(1) / lengths.sum(1)).mean().item()
        samples = (1000 * (weights @ gain.T) / (weights @ lengths.T)).mean(1)
        margins[f"refit_vs_{right}"] = {
            "fewer_misses_per_1000": point,
            "paired_ci95": torch.quantile(
                samples, torch.tensor([0.025, 0.975], dtype=torch.float64)
            ).tolist(),
        }
    return margins


def archive(tables):
    return {
        method: {lang: [rows[i] for i in sorted(rows)] for lang, rows in langs.items()}
        for method, langs in tables.items()
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--phrases", type=Path, required=True)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    args = ap.parse_args()
    root, out = args.root, args.out
    torch.set_num_threads(3)
    frozen = load(out / "results/hybrid_frozen.json")
    grid = list(WEIGHTS)
    assert grid == frozen["fixed_grid"] and frozen["fixed_weight"] == 0.75
    confirm(
        out / "results/seed_study_calibration_protocol.json",
        {
            "timing": "Post hoc to seed 17 frozen-policy results. New constant weight was selected from development data alone, with the rule fixed before fitting.",
            "fit": "FLORES dev aligned zero-based IDs mod 5 in {3,4}; minimize ten-language macro top-3 error. Ties choose smallest neural weight.",
            "weight_grid": grid,
            "seeds": list(SEEDS),
            "source_phrase_sha256": SOURCE["source_sha256"],
            "endpoints": "FLORES devtest and the external English text-entry phrase set; no tuning on either source.",
            "uncertainty": "2,000 paired percentile draws, resampling each aligned sentence ID or English phrase ID across contrasted methods.",
        },
    )
    vocab = load(root / "data/vocab.json")
    index = {c: i for i, c in enumerate(vocab)}
    train = (root / "data/train.txt").read_text(encoding="utf8")
    lex = Lexicon(train, vocab)
    dev = read_split(root, "dev")
    ids = [i for i in range(997) if i % 5 in (3, 4)]
    assert len(ids) == 398 and all(len(v) == 997 for v in dev.values())
    for seed in (args.seed,) if args.seed is not None else SEEDS:
        checkpoint = out / f"checkpoints/seed_study/seed_{seed}.pt"
        log = load(out / f"results/seed_study_training_{seed}.json")
        assert log["complete"] and log["checkpoint_sha256"] == sha(checkpoint)
        model = make_model(root, len(vocab))
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        model.eval()
        dev_stats = summaries(score(dev, ids, grid, model, lex, index))
        weight = min(grid, key=lambda w: dev_stats[f"weight_{w:g}"]["macro_top3_error"])
        decision = {
            "seed": seed,
            "weight": weight,
            "dev_selection": dev_stats,
            "n_dev_ids": len(ids),
            "checkpoint_sha256": log["checkpoint_sha256"],
        }
        confirm(out / f"results/seed_study_calibration_frozen_{seed}.json", decision)
        print(f"seed {seed} dev-selected neural weight {weight}", flush=True)
        # Only now read evaluation inputs.
        raw = verified_bytes(args.phrases, SOURCE["source_sha256"]).decode("ascii").splitlines()
        train_lines = set(train.splitlines())
        phrases = [s for s in dict.fromkeys(raw) if s and s not in train_lines]
        assert len(phrases) == 500 and sum(map(len, phrases)) == 14310
        result = {}
        per_id = {}
        for label, corpus, bootseed in (
            ("flores_devtest", read_split(root, "devtest"), 20261202),
            ("english_typing", {"en": phrases}, 230),
        ):
            t = score(corpus, None, sorted({0.0, 0.75, weight}), model, lex, index)
            result[label] = {"methods": summaries(t), "contrasts": compare(t, weight, bootseed)}
            per_id[label] = archive(t)
        write_json(out / f"results/seed_study_calibration_sentences_{seed}.json", per_id)
        write_json(
            out / f"results/seed_study_calibration_{seed}.json",
            {"seed": seed, "weight": weight, "evaluation": result},
        )
        print(f"seed {seed} calibration diagnostic complete", flush=True)
    if all((out / f"results/seed_study_calibration_{s}.json").is_file() for s in SEEDS):
        merged = {str(s): load(out / f"results/seed_study_calibration_{s}.json") for s in SEEDS}
        write_json(out / "results/seed_study_calibration_summary.json", {"per_seed": merged})


if __name__ == "__main__":
    main()
