"""Descriptive English typing-phrase transfer of the three fixed-budget replications.

Run after seed_study.py train. Provide the MacKenzie--Soukoreff authors' original
phrases2.txt via --phrases. Source text is never written to the results.
"""

import argparse
import torch
from pathlib import Path

from hybrid import Lexicon, evaluate, write_json
from seed_study import SEEDS, confirm, load, make_model, sha
from typing_transfer import (
    FROZEN_SHA256,
    METHODS,
    SOURCE,
    TRAIN_SHA256,
    VOCAB_SHA256,
    summarize,
    verified_bytes,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--phrases", required=True, type=Path)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    args = ap.parse_args()
    root, out = args.root, args.out
    torch.set_num_threads(2)
    raw = verified_bytes(args.phrases, SOURCE["source_sha256"]).decode("ascii").splitlines()
    train = verified_bytes(root / "data/train.txt", TRAIN_SHA256).decode("utf8")
    vocab = load(root / "data/vocab.json")
    verified_bytes(root / "data/vocab.json", VOCAB_SHA256)
    unique = list(dict.fromkeys(raw))
    train_lines = set(train.splitlines())
    keep = [s for s in unique if s and s not in train_lines]
    assert len(keep) == 500 and sum(map(len, keep)) == 14310
    frozen_path = out / "results/hybrid_frozen.json"
    verified_bytes(frozen_path, FROZEN_SHA256)
    confirm(
        out / "results/seed_study_transfer_protocol.json",
        {
            "registered_after": "After the primary model's English transfer scores were known and before measuring these seed checkpoints.",
            "analysis": "Descriptive follow-up conditional on these three models; preserved phrase case and spaces. No model tuning.",
            "sample": SOURCE,
            "phrase_count": len(keep),
            "positions": sum(map(len, keep)),
            "seed_list": list(SEEDS),
            "filter": "Exclude duplicate and blank strings and exact training lines. Sensitivity also excludes exact train substrings.",
            "metric": "Paired difference in pooled top-3 misses per 1,000 characters, 2,000 phrase bootstrap draws with seed 230",
            "original_gate_sha256": FROZEN_SHA256,
        },
    )
    lex = Lexicon(train, vocab)
    vocab_index = {c: i for i, c in enumerate(vocab)}
    included = [i for i, s in enumerate(keep) if s not in train]
    assert len(included) == 498
    frozen = load(frozen_path)
    for seed in (args.seed,) if args.seed is not None else SEEDS:
        checkpoint = out / f"checkpoints/seed_study/seed_{seed}.pt"
        record = load(out / f"results/seed_study_training_{seed}.json")
        assert record["complete"] and record["checkpoint_sha256"] == sha(checkpoint)
        model = make_model(root, len(vocab))
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        model.eval()
        table = evaluate({"en": keep}, lex, model, vocab_index, "cpu", 8, frozen["gate"], frozen)
        rows = torch.tensor(
            [[table[m]["en"][i] for m in METHODS] for i in range(len(keep))], dtype=torch.int64
        )
        assert torch.equal(rows[:, 0, 0], torch.tensor(list(map(len, keep))))
        obj = dict(
            seed=seed,
            checkpoint_sha256=record["checkpoint_sha256"],
            overall=summarize(rows),
            substring_sensitivity=summarize(rows[included]),
            rows={
                "columns": ["positions", "hits1", "hits3", "calls"],
                "methods": METHODS,
                "by_source_phrase_id": rows.tolist(),
            },
        )
        write_json(out / f"results/seed_study_transfer_{seed}.json", obj)
    if all((out / f"results/seed_study_transfer_{s}.json").is_file() for s in SEEDS):
        merged = {
            str(s): load(out / f"results/seed_study_transfer_{s}.json")["overall"] for s in SEEDS
        }
        baseline = [r["methods"]["ngram"]["hits3"] for r in merged.values()]
        assert len(set(baseline)) == 1
        write_json(
            out / "results/seed_study_transfer_summary.json",
            {
                "sample": SOURCE["name"],
                "phrases": len(keep),
                "positions": sum(map(len, keep)),
                "purpose": "Descriptive cross-domain replication with all original frozen configuration values.",
                "per_seed": merged,
            },
        )


if __name__ == "__main__":
    main()
