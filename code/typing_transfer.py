"""External English text-entry transfer with the frozen FLORES-selected models.

Download the authors' phrase file to a local cache, then pass its location:
    curl -fL https://www.yorku.ca/mack/phrases2.txt -o /tmp/phrases2.txt
    python code/typing_transfer.py --root baseline --phrases /tmp/phrases2.txt
The authors' published phrase list is not redistributed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from everyday_final import predictions
from hybrid import Lexicon, counts, get_model, mix, neural_weight, run_batches

SOURCE = {
    "name": "MacKenzie and Soukoreff English text-entry phrase set",
    "authors": "I. Scott MacKenzie and R. William Soukoreff",
    "paper": "https://www.yorku.ca/mack/chi03b.html",
    "public_data": "https://www.yorku.ca/mack/phrases2.txt",
    "research_use_statement": "https://www.yorku.ca/mack/RN-PhraseSet.html",
    "permissions": "The author invites researchers to use the phrase set. Source text is not redistributed.",
    "source_sha256": "7e6e3f230a5b7930ed9446bbd07b90ff0877e93ca04db3215cf2e8fc5d2a7f14",
}
FROZEN_SHA256 = "3f6323902c1ab15553f06fca78b3492480ce5a6812a6cbc19571290d3933c6ea"
TRANSFORMER_SHA256 = "1286a4e1fad708706924d89ae11ce1376ce8a6ecfd02bb9404491398cba6aa9f"
TRAIN_SHA256 = "242ea33ed703fdc0513ff5395a638f1cc1768da175711b4bf83b5ea22332c943"
VOCAB_SHA256 = "7db9eb4312746491b78e7159ae5bf24e2621177b420d3f3b64489dd8502c8bb6"
METHODS = ("ngram", "transformer", "fixed", "learned", "cascade")
STRATA = ("phrase_initial", "word_initial_after_space", "word_continuation", "space")
FIELDS = ("positions", "hits1", "hits3", "calls")
PAIRS = (("cascade", "ngram"), ("fixed", "ngram"), ("learned", "ngram"),
         ("transformer", "ngram"), ("cascade", "fixed"))
RESAMPLES, SEED = 2000, 230


def verified_bytes(path, sha256):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"{path.name} differs from the frozen file")
    return raw


def position_class(s, i):
    if s[i] == " ":
        return 3
    if i == 0:
        return 0
    if s[i - 1] == " ":
        return 1
    return 2


@torch.inference_mode()
def score(root, phrases, train, vocab, frozen):
    index = {c: i for i, c in enumerate(vocab)}
    model = get_model(root, len(vocab))
    lex = Lexicon(train, vocab)
    rows = torch.zeros((len(phrases), len(STRATA), len(METHODS), len(FIELDS)), dtype=torch.int64)
    batches = run_batches(phrases, list(range(len(phrases))), lex, model, index, "cpu", batch=8)
    for ids, lengths, target, ng, nn, features in batches:
        alpha = neural_weight(features, frozen["gate"])
        call = alpha >= frozen["threshold"]
        ng_hits, nn_hits = counts(ng, target), counts(nn, target)
        fixed = counts(mix(ng, nn, frozen["fixed_weight"]), target)
        learned = counts(mix(ng, nn, alpha[:, None]), target)
        cascade = torch.where(call[:, None], learned, ng_hits)
        hits = torch.stack((ng_hits, nn_hits, fixed, learned, cascade), dim=1)
        calls = torch.ones(hits.shape[:2], dtype=torch.int64)
        calls[:, 0], calls[:, -1] = 0, call
        values = torch.cat((torch.ones_like(calls)[:, :, None], hits.long(), calls[:, :, None]), dim=2)
        for i, phrase_rows in zip(ids, values.split(lengths)):
            strata = torch.tensor([position_class(phrases[i], j) for j in range(len(phrases[i]))])
            rows[i].index_add_(0, strata, phrase_rows)
    assert torch.equal(rows[:, :, 0, 0].sum(1), torch.tensor(list(map(len, phrases))))
    first = predictions(phrases[0][:1], model, lex, vocab, index, frozen)[0]
    return rows, first["candidates"]


def summarize(rows):
    """Aggregate over targets. Each draw resamples entire paired phrases."""
    n_phrases = rows.shape[0]
    totals = rows.sum(0)
    sample = torch.randint(n_phrases, (RESAMPLES, n_phrases), generator=torch.Generator().manual_seed(SEED))
    sample += n_phrases * torch.arange(RESAMPLES)[:, None]
    weights = torch.bincount(sample.flatten(), minlength=RESAMPLES*n_phrases).reshape(RESAMPLES, n_phrases)
    boot = (weights.double() @ rows.double().reshape(n_phrases, -1)).reshape(RESAMPLES, len(METHODS), len(FIELDS))
    n = int(totals[0, 0])
    methods = {}
    for i, name in enumerate(METHODS):
        pos, h1, h3, calls = totals[i].tolist()
        assert pos == n
        methods[name] = dict(positions=n, hits1=h1, hits3=h3, calls=calls,
                             top1_error=1-h1/n, top3_error=1-h3/n, call_rate=calls/n)
    effects = {}
    for left, right in PAIRS:
        a, b = METHODS.index(left), METHODS.index(right)
        gain = 1000 * (totals[a, 2] - totals[b, 2]).item() / n
        draws = 1000 * (boot[:, a, 2] - boot[:, b, 2]) / boot[:, 0, 0]
        interval = draws.quantile(torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
        effects[f"{left}_vs_{right}"] = {"fewer_misses_per_1000": gain, "ci95": interval}
    return {"methods": methods, "comparisons": effects}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path, help="Baseline code, data, and checkpoint directory.")
    ap.add_argument("--phrases", required=True, type=Path, help="Unmodified York University phrases2.txt.")
    project = Path(__file__).resolve().parents[1]
    ap.add_argument("--frozen", type=Path, default=project / "results/hybrid_frozen.json")
    ap.add_argument("--output", type=Path, default=project / "results/typing_transfer.json")
    args = ap.parse_args()
    torch.set_num_threads(1)
    corpus = verified_bytes(args.phrases, SOURCE["source_sha256"]).decode("ascii").splitlines()
    train = verified_bytes(args.root / "data/train.txt", TRAIN_SHA256).decode("utf-8")
    frozen = json.loads(verified_bytes(args.frozen, FROZEN_SHA256))
    verified_bytes(args.root / "results/transformer.pt", TRANSFORMER_SHA256)
    vocab = json.loads(verified_bytes(args.root / "data/vocab.json", VOCAB_SHA256))
    eligible = set(vocab[2:])
    train_lines = set(train.splitlines())
    unique = list(dict.fromkeys(corpus))
    keep = [s for s in unique if s and s not in train_lines]
    also_substring = [s in train for s in keep]
    assert all(s and all(c.isascii() and (c.isalpha() or c == " ") for c in s) for s in keep)
    rows, initial_candidates = score(args.root, keep, train, vocab, frozen)
    flores_english = (args.root / "data/flores/devtest/en.txt").read_text(encoding="utf-8").splitlines()
    all_counts = rows.sum(1)
    included = [i for i, overlaps in enumerate(also_substring) if not overlaps]
    result = {
        "source": SOURCE,
        "protocol": {
            "primary": "Cascade minus 7-gram number of hits per 1,000 targets; positive means fewer misses.",
            "case": "Preserve published capitalization and internal spaces; remove only line terminators.",
            "exclusions": "Exclude blank lines, exact duplicate phrases after first occurrence, and exact training lines.",
            "sensitivity": "Also exclude whole phrases appearing anywhere as exact case-sensitive substrings in the training corpus.",
            "uncertainty": "Paired percentile bootstrap over phrases, aggregated as sums of hits divided by sums of targets.",
            "bootstrap_replicates": RESAMPLES, "bootstrap_seed": SEED,
            "derived_strata": "Mutually exclusive target classes, including sentence-initial and post-space word-initial letters. Intervals are pointwise.",
            "training_data_sha256": TRAIN_SHA256, "vocabulary_sha256": VOCAB_SHA256,
            "transformer_sha256": TRANSFORMER_SHA256, "gate_file_sha256": FROZEN_SHA256,
            "threshold": frozen["threshold"], "fixed_neural_weight": frozen["fixed_weight"],
            "tuning": "All predictors and operating points inherited unchanged from FLORES dev. No training, calibration or selection on this transfer set.",
        },
        "dataset": {
            "published_records": len(corpus), "duplicates": len(corpus)-len(unique), "blank_unique": unique.count(""),
            "exact_training_lines_excluded": sum(s in train_lines for s in unique if s),
            "primary_phrases": len(keep), "primary_characters": sum(map(len, keep)),
            "out_of_vocabulary_targets": sum(c not in eligible for s in keep for c in s),
            "primary_phrases_found_as_train_substrings": sum(also_substring),
            "sensitivity_phrases": len(included), "sensitivity_characters": sum(len(keep[i]) for i in included),
        },
        "empty_prefix_diagnostic": {
            "candidates": initial_candidates,
            "target_initial_uppercase": sum(s[0].isupper() for s in keep),
            "typing_phrases": len(keep),
            "reference_flores_english_uppercase_initial": sum(s[0].isupper() for s in flores_english),
            "reference_flores_english_phrases": len(flores_english),
            "description": "Post hoc descriptive capitalization comparison; no recasing or model changes.",
        },
        "overall": summarize(all_counts),
        "training_substring_sensitivity": summarize(all_counts[included]),
        "strata": {name: summarize(rows[:, i]) for i, name in enumerate(STRATA)},
        "phrase_audit": {"columns": FIELDS, "methods": METHODS,
                         "comment": "Rows follow original corpus order after exclusions; no source text included.",
                         "counts": all_counts.tolist()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(args.output)
    print(json.dumps({"data": result["dataset"], "overall": result["overall"]}, indent=2))


if __name__ == "__main__":
    main()
