"""Compare a train-frequency first key with the frozen tagged mixture on new MASSIVE IDs."""
import argparse
from pathlib import Path
import sys
import tarfile

import torch

from hybrid import Lexicon, mix, write_json
from locale_eval import fit_bos_prior
from locale_model import LOCALE_IDS, load_locale_model
from prepare_massive import LOCALES, SOURCE_SHA256, test_partition
from seed_study import load, sha


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "project", "archive"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    results = args.project / "results"
    manifest = load(results / "massive_manifest.json")
    protocol = load(results / "first_key_protocol.json")
    assert sha(results / "massive_manifest.json") == protocol["previous_manifest_sha256"]
    assert sha(args.archive) == manifest["source_sha256"] == SOURCE_SHA256
    sys.path.insert(0, str(args.root.resolve()))
    from prepare_data import clean

    with tarfile.open(args.archive, "r:gz") as archive:
        texts = {lang: {i: clean(t) for i, t in test_partition(archive, locale).items()}
                 for lang, locale in LOCALES.items()}
    old = manifest["selected_ids"]
    remaining = sorted(set.intersection(*(set(v) for v in texts.values())) - set(old))
    assert len(old) == 500 and len(remaining) == manifest["common_test_ids"] - len(old)
    train = (args.root / "data/train.txt").read_text(encoding="utf8")
    train_lines = set(train.split("\n"))
    reasons = {"empty": set(), "train_match": set(), "previous_same_locale_text": set()}
    for lang, corpus in texts.items():
        earlier = {corpus[i] for i in old}
        for i in remaining:
            t = corpus[i]
            if not t:
                reasons["empty"].add(i)
            if t in train_lines and t:
                reasons["train_match"].add(i)
            if t in earlier:
                reasons["previous_same_locale_text"].add(i)
    ids = sorted(set(remaining) - set.union(*reasons.values()))
    vocab = load(args.root / "data/vocab.json")
    priors = fit_bos_prior(args.root, results)
    lexical, _ = Lexicon(train, vocab).prefix("")
    lengths = torch.tensor([[len(texts[lang][i]) for i in ids] for lang in LOCALES], dtype=torch.float64)
    gains, candidates, per_seed, start_coverage = [], {}, {}, []
    for seed in (17, 29, 43):
        ck = args.project / f"checkpoints/locale/seed_{seed}.pt"
        assert sha(ck) == load(results / f"locale_training_{seed}.json")["checkpoint_sha256"]
        model = load_locale_model(args.root, ck, "cpu")
        reference = load(results / f"locale_eval_{seed}.json")["datasets"]["massive"]["strata"]["bos"]["by_language"]
        tagged_hits, prior_hits = [], []
        candidates[seed] = {}
        for lang, corpus in texts.items():
            logits = model(torch.zeros((1, 1), dtype=torch.long), LOCALE_IDS[lang])[0, 0]
            logits[:2] = -torch.inf
            top = [vocab[j] for j in mix(lexical, logits.softmax(-1), .75).topk(3).indices]
            prior = priors[lang]["candidates"]
            # Exact parity with published full-sequence replay on the discovery IDs.
            for name, choices in [("tagged_fixed", top), ("bos_only_fixed", prior)]:
                saved = reference[lang]["top3_error"][name]
                assert sum(corpus[i][0] not in choices for i in old) == round(len(old) * saved)
            tagged_hits.append([int(corpus[i][0] in top) for i in ids])
            prior_hits.append([int(corpus[i][0] in prior) for i in ids])
            candidates[seed][lang] = {"tagged": top, "train_prior": prior}
        t, p = (torch.tensor(x, dtype=torch.float64) for x in (tagged_hits, prior_hits))
        delta = p - t  # Every subsequent candidate set is identical at a shared gold prefix.
        gains.append(delta)
        per_seed[seed] = (1000 * delta.sum(1) / lengths.sum(1)).mean().item()
        start_coverage.append([p.mean().item(), t.mean().item()])
    avg = torch.stack(gains).mean(0)
    draws = torch.randint(len(ids), (2000, len(ids)), generator=torch.Generator().manual_seed(230))
    freq = torch.zeros(draws.shape, dtype=torch.float64)
    freq.scatter_add_(1, draws, torch.ones_like(freq))
    boot = (1000 * (freq @ avg.T) / (freq @ lengths.T)).mean(1)
    ci = boot.quantile(boot.new_tensor([.025, .975])).tolist()
    estimate = (1000 * avg.sum(1) / lengths.sum(1)).mean().item()
    summary = {"protocol_sha256": sha(results / "first_key_protocol.json"),
               "candidate_ids_before_filter": len(remaining), "retained_ids": ids,
               "excluded_ids_by_reason": {k: sorted(v) for k, v in reasons.items()},
               "n_aligned": len(ids), "n_commands": lengths.numel(), "n_characters": int(lengths.sum()),
               "primary_fewer_misses_per_1000": estimate, "paired_text_ci95": ci,
               "per_seed": per_seed, "first_character_top3_coverage_prior_then_tagged": torch.tensor(start_coverage, dtype=torch.float64).mean(0).tolist(),
               "candidate_sets": candidates}
    write_json(results / "first_key_confirmation.json", summary)
    print({k: v for k, v in summary.items() if k not in ("retained_ids", "candidate_sets")})


if __name__ == "__main__":
    main()
