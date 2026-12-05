"""Evaluate full-budget Transformer checkpoints under the frozen follow-up protocol.

Run 'score --seed 0' to import and cross-check the historical reference. Run
'score --seed N' for each completed replica, then 'summarize'. --root contains
the original baseline code and data. --out contains the frozen study artifacts.
"""

import argparse
import statistics
from pathlib import Path

import torch

from benefit_router import make_scorer
from hybrid import Lexicon, counts, mix, neural_weight, read_split, record, run_batches, summaries, write_json
from seed_study import confirm, load, make_model, sha
from seed_study_calibration import archive, score as score_grid
from typing_transfer import METHODS as REFERENCE_METHODS, SOURCE, TRANSFORMER_SHA256, verified_bytes


def verify_hash(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Digest mismatch: {path.name}")


def load_phrases(path, train, expected):
    lines = verified_bytes(path, SOURCE["source_sha256"]).decode("ascii").splitlines()
    excluded = set(train.splitlines())
    phrases = [s for s in dict.fromkeys(lines) if s and s not in excluded]
    if (len(phrases), sum(map(len, phrases))) != (expected["aligned_ids"], expected["positions"]):
        raise ValueError("External typing text or target count differs from the protocol")
    return {"en": phrases}


@torch.inference_mode()
def score_test(corpus, model, lex, index, alpha_refit, frozen, benefit, mass):
    rows = {}
    predict_benefit = make_scorer(benefit["model"])
    for lang, texts in corpus.items():
        for group, lengths, y, ng, nn, features in run_batches(
            texts, list(range(len(texts))), lex, model, index, "cpu", 8
        ):
            ng_hits, nn_hits = counts(ng, y), counts(nn, y)
            fixed = counts(mix(ng, nn, frozen["fixed_weight"]), y)
            refit = {0: ng_hits, 1: nn_hits, frozen["fixed_weight"]: fixed}.get(alpha_refit)
            if refit is None:
                refit = counts(mix(ng, nn, alpha_refit), y)
            alpha = neural_weight(features, frozen["gate"])
            learned = counts(mix(ng, nn, alpha[:, None]), y)
            systems = {
                "ngram": (ng_hits, 0), "transformer": (nn_hits, 1), "fixed": (fixed, 1),
                "refit": (refit, int(alpha_refit > 0)), "learned": (learned, 1),
            }
            for name, calls in (
                ("cascade", alpha >= frozen["threshold"]),
                ("mass", features[:, 3] <= mass["threshold"]),
                ("benefit", predict_benefit(features) >= benefit["decision"]["threshold"]),
            ):
                systems[name] = (torch.where(calls[:, None], learned, ng_hits), calls.int())
            record(group, lengths, systems, rows, lang)
    return archive(rows)


def historical_flores(results):
    primary = load(results / "hybrid_devtest_sentences.json")["rows"]
    secondary = load(results / "benefit_router_sentences.json")["methods"]
    for a, b in (("ngram", "ngram"), ("learned", "learned"), ("cascade", "original")):
        if primary[a] != secondary[b]:
            raise ValueError(f"Historical FLORES archives disagree on {a}")
    return {**primary, "refit": primary["fixed"], "mass": secondary["mass"], "benefit": secondary["benefit"]}


def verify_reference_typing(results, rows):
    archive_rows = load(results / "typing_transfer.json")["phrase_audit"]
    if tuple(archive_rows["methods"]) != REFERENCE_METHODS:
        raise ValueError("Historical typing method order changed")
    for i, name in enumerate(REFERENCE_METHODS):
        if rows[name]["en"] != [per_id[i] for per_id in archive_rows["counts"]]:
            raise ValueError(f"Historical York counts could not be reproduced for {name}")
    archived_controls = load(results / "benefit_router.json")["york"]
    for name in ("benefit", "mass"):
        n, h1, h3, calls = map(sum, zip(*rows[name]["en"]))
        expected = archived_controls[name]
        observed = [1 - h1 / n, 1 - h3 / n, calls / n]
        published = [expected[k] for k in ("top1_error", "top3_error", "macro_calls")]
        if any(abs(a - b) > 1e-12 for a, b in zip(observed, published)):
            raise ValueError(f"Published York accuracy/call rate disagrees for {name}")


def score_metrics(rows, spec, pairs):
    """Summarize counts by language and bootstrap paired contrasts on shared texts."""
    languages = sorted(rows["ngram"])
    arrays = {
        m: torch.tensor([by_lang[lang] for lang in languages], dtype=torch.int64)
        for m, by_lang in rows.items()
    }
    lengths = arrays["ngram"][:, :, 0]
    if list(lengths.shape) != [spec["languages"], spec["aligned_ids"]] or lengths.sum().item() != spec["positions"]:
        raise ValueError("Unexpected language, sentence or character count")
    if not (lengths > 0).all():
        raise ValueError("Unscorable sentence in frozen benchmark")
    metrics = {}
    for method, a in arrays.items():
        n, h1, h3, calls = a.unbind(2)
        if not torch.equal(n, lengths) or not ((0 <= h1) & (h1 <= h3) & (h3 <= n) & (0 <= calls) & (calls <= n)).all():
            raise ValueError(f"Malformed or misaligned per-sentence counts for {method}")
        n, h1, h3, calls = a.sum(1).double().T
        by_lang = torch.stack((1 - h1 / n, 1 - h3 / n, calls / n), dim=1)
        keys = ("top1_error", "top3_error", "call_rate")
        metrics[method] = dict(zip(keys, by_lang.mean(0).tolist()))
        metrics[method]["by_language"] = {
            lang: dict(zip(keys, data)) for lang, data in zip(languages, by_lang.tolist())
        }

    n = spec["aligned_ids"]
    draws = torch.randint(n, (2000, n), generator=torch.Generator().manual_seed(230))
    weights = torch.zeros(draws.shape, dtype=torch.float64)
    weights.scatter_add_(1, draws, torch.ones_like(weights))
    denominator = weights @ lengths.double().T
    effects = {}
    for left, right in pairs:
        gains = arrays[left][:, :, 2] - arrays[right][:, :, 2]
        point = 1000 * (gains.sum(1).double() / lengths.sum(1)).mean()
        samples = 1000 * ((weights @ gains.double().T) / denominator).mean(1)
        bounds = torch.quantile(samples, samples.new_tensor([0.025, 0.975]))
        effects[f"{left}_vs_{right}"] = {"fewer_misses_per_1000": point.item(), "text_ci95": bounds.tolist()}
    return {"methods": metrics, "contrasts": effects}


def score_checkpoint(args, *, artifact_prefix="fullbudget_eval"):
    root, out, seed = args.root, args.out, args.seed
    results = out / "results"
    protocol_path = results / "fullbudget_eval_protocol.json"
    protocol = load(protocol_path)
    for name, digest in protocol["input_hashes"].items():
        verify_hash(results / name, digest)
    for line in (out / "baseline/data.sha256").read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        verify_hash(root / Path(filename).relative_to("baseline"), digest)
    checkpoint = args.checkpoint or (
        root / "results/transformer.pt" if seed == 0 else out / f"checkpoints/fullbudget/seed_{seed}.pt"
    )
    if seed == 0:
        log = load(root / "results/transformer.json")
        if log["args"]["seed"] != 0 or log["steps"] * log["args"]["batch"] * log["args"]["block"] != protocol["replica_targets_per_seed"]:
            raise ValueError("Historical training budget differs")
        digest = TRANSFORMER_SHA256
    else:
        if seed not in protocol["replica_seeds"]:
            raise ValueError(f"Seed {seed} is outside the frozen protocol")
        log = load(args.training_log or results / f"fullbudget_training_{seed}.json")
        if not log["complete"] or log["seed"] != seed or log["steps"] != 8655 or log["sampled_targets"] != protocol["replica_targets_per_seed"]:
            raise ValueError("Replica is incomplete or its training budget differs")
        digest = log["checkpoint_sha256"]
    verify_hash(checkpoint, digest)
    frozen = load(results / "hybrid_frozen.json")
    benefit = load(results / "benefit_router_frozen.json")
    mass = load(results / "routing_control_rule.json")
    vocab = load(root / "data/vocab.json")
    index = {c: i for i, c in enumerate(vocab)}
    model = make_model(root, len(vocab))
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    model.eval()
    train = (root / "data/train.txt").read_text(encoding="utf8")
    lex = Lexicon(train, vocab)

    grid = protocol["weight_grid"]
    if seed == 0:
        selected = load(results / "hybrid_dev_selection.json")
        losses = {f"{w:g}": selected[f"fixed_{w:g}"]["macro_top3_error"] for w in grid}
    else:
        dev = read_split(root, "dev")
        ids = [i for i in range(997) if i % 5 in (3, 4)]
        if len(dev) != 10 or any(len(sentences) != 997 for sentences in dev.values()) or len(ids) != 398:
            raise ValueError("FLORES development IDs differ from the registered selection split")
        selection = summaries(score_grid(dev, ids, grid, model, lex, index))
        losses = {f"{w:g}": selection[f"weight_{w:g}"]["macro_top3_error"] for w in grid}
    alpha_refit = min(grid, key=lambda w: losses[f"{w:g}"])
    decision = {
        "seed": seed, "checkpoint_sha256": digest, "protocol_sha256": sha(protocol_path),
        "dev_top3_error_by_weight": losses, "selected_weight": alpha_refit,
    }
    confirm(results / f"{artifact_prefix}_frozen_{seed}.json", decision)
    print(f"Seed {seed}: dev selection frozen (alpha={alpha_refit:g})", flush=True)
    if seed == 0 and alpha_refit != frozen["fixed_weight"]:
        raise ValueError("Unable to reproduce historical dev-selected fixed weight")
    phrases = load_phrases(args.phrases, train, protocol["datasets"]["english_typing"])
    args_eval = (model, lex, index, alpha_refit, frozen, benefit, mass)
    rows = {
        "flores_devtest": historical_flores(results) if seed == 0 else score_test(read_split(root, "devtest"), *args_eval),
        "english_typing": score_test(phrases, *args_eval),
    }
    if seed == 0:
        verify_reference_typing(results, rows["english_typing"])
    paired = protocol["primary_paired_contrasts"] + protocol["secondary_paired_contrasts"]
    metric = {split: score_metrics(table, protocol["datasets"][split], paired) for split, table in rows.items()}
    row_file = results / f"{artifact_prefix}_sentences_{seed}.json"
    write_json(row_file, rows)
    summary = {
        **decision, "device_trained": log["device"], "device_evaluated": "cpu",
        "source": "historical, time-scheduled" if seed == 0 else "replication, step-scheduled",
        "sentence_count_file": row_file.name, "sentence_count_sha256": sha(row_file),
        "evaluation": metric,
    }
    write_json(results / f"{artifact_prefix}_{seed}.json", summary)
    print(f"Seed {seed}: evaluation complete", flush=True)


def across_replicas(values):
    return {
        "mean": statistics.mean(values), "sample_sd": statistics.stdev(values),
        "min": min(values), "max": max(values),
    }


def summarize_replicas(out):
    results = out / "results"
    protocol_path = results / "fullbudget_eval_protocol.json"
    spec = load(protocol_path)
    seeds = spec["replica_seeds"]
    runs = {s: load(results / f"fullbudget_eval_{s}.json") for s in [0, *seeds]}
    if len({v["checkpoint_sha256"] for v in runs.values()}) != len(runs):
        raise ValueError("Independent runs must have distinct final weights")
    reference = None
    for seed, run in runs.items():
        if run["seed"] != seed or run["protocol_sha256"] != sha(protocol_path):
            raise ValueError("Result provenance mismatch")
        row_file = results / run["sentence_count_file"]
        verify_hash(row_file, run["sentence_count_sha256"])
        rows = load(row_file)
        baseline = {
            split: {
                "ngram": methods["ngram"],
                "routing_calls": {
                    method: {lang: [row[3] for row in counts] for lang, counts in methods[method].items()}
                    for method in ("cascade", "mass", "benefit")
                },
            }
            for split, methods in rows.items()
        }
        if reference is not None and baseline != reference:
            raise ValueError("The aligned texts, count baseline or frozen call decisions changed across runs")
        reference = baseline
    across, contrasts = {}, {}
    for split in spec["datasets"]:
        across[split] = {}
        for name in spec["systems"]:
            vals = [runs[s]["evaluation"][split]["methods"][name]["top3_error"] for s in seeds]
            across[split][name] = across_replicas(vals)
        contrasts[split] = {}
        for left, right in spec["primary_paired_contrasts"] + spec["secondary_paired_contrasts"]:
            name = f"{left}_vs_{right}"
            values = [runs[s]["evaluation"][split]["contrasts"][name]["fewer_misses_per_1000"] for s in seeds]
            contrasts[split][name] = across_replicas(values)
    write_json(results / "fullbudget_eval_summary.json", {
        "protocol_sha256": sha(protocol_path), "historical_seed0": runs[0],
        "replicas": {s: runs[s] for s in seeds}, "replica_top3_error": across,
        "replica_fewer_misses_per_1000": contrasts,
        "note": spec["uncertainty"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    score = sub.add_parser("score")
    score.add_argument("--root", required=True, type=Path)
    score.add_argument("--out", required=True, type=Path)
    score.add_argument("--phrases", required=True, type=Path)
    score.add_argument("--seed", required=True, type=int)
    score.add_argument("--checkpoint", type=Path)
    score.add_argument("--training-log", type=Path)
    score.add_argument("--threads", type=int, default=2)
    sub.add_parser("summarize").add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "summarize":
        summarize_replicas(args.out)
    else:
        torch.set_num_threads(args.threads)
        score_checkpoint(args)


if __name__ == "__main__":
    main()
