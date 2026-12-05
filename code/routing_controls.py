"""Compare routing policies holding both predictors fixed; calibrate on dev only."""
import argparse
import json
from pathlib import Path

import torch

from hybrid import (Lexicon, counts, get_model, mix, neural_weight, read_split,
                    run_batches, write_json)


def calibrate(lexicon, dev, size, budget):
    """Give each language equal total weight for the confidence quantile."""
    masses, weights = [], []
    for sents in dev.values():
        subset = [s for i, s in enumerate(sents) if i % 5 >= 3]
        n = sum(map(len, subset))
        for s in subset:
            probabilities = torch.empty((len(s), size))
            features = torch.empty((len(s), 4))
            lexicon.sentence(s, probabilities, features)
            masses.append(features[:, 3].clone())
            weights.append(torch.full((len(s),), 1 / (len(dev) * n), dtype=torch.float64))
    mass, order = torch.cat(masses).sort()
    cumulative = torch.cat(weights)[order].cumsum(dim=0)
    # Boundaries follow complete equal-score groups, since tied prefixes route together.
    last = torch.ones(len(mass), dtype=torch.bool)
    last[:-1] = mass[1:] != mass[:-1]
    possible = torch.where(last)[0]
    idx = possible[(cumulative[possible] - budget).abs().argmin()]
    return {"threshold": mass[idx].item(), "dev_call_rate": cumulative[idx].item(),
            "target_call_rate": budget, "comparison": "call when n-gram top3 mass <= threshold"}


def paired_intervals(rows, reference, draws=2000):
    n = reference.shape[1]
    rng = torch.Generator().manual_seed(230)
    indices = torch.randint(n, (draws, n), generator=rng)
    frequency = torch.zeros((draws, n), dtype=torch.float64)
    frequency.scatter_add_(1, indices, torch.ones_like(indices, dtype=torch.float64))
    denominator = frequency @ reference[:, :, 0].T
    results = {}
    for method, table in rows.items():
        gain = reference[:, :, 1] - table[:, :, 1]
        difference = 1000 * (gain.sum(1) / reference[:, :, 0].sum(1)).mean()
        samples = (1000 * (frequency @ gain.T) / denominator).mean(1)
        results[method] = {"cascade_fewer_misses_per_1000": difference.item(),
                           "ci95": torch.quantile(samples, torch.tensor([.025, .975], dtype=torch.float64)).tolist()}
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    root, out = args.root, args.results
    config = json.loads((out / "hybrid_frozen.json").read_text())
    dev = json.loads((out / "hybrid_dev_selection.json").read_text())
    target_rate = dev[f"cascade_{config['threshold']:g}"]["macro_neural_call_rate"]
    vocab = json.loads((root / "data/vocab.json").read_text())
    index = {c: i for i, c in enumerate(vocab)}
    lexicon = Lexicon((root / "data/train.txt").read_text(encoding="utf-8"), vocab)
    mass_rule = calibrate(lexicon, read_split(root, "dev"), len(vocab), target_rate)
    write_json(out / "routing_control_rule.json", mass_rule)
    model = get_model(root, len(vocab))
    archived = json.loads((out / "hybrid_devtest_sentences.json").read_text())["rows"]
    rows = {k: [] for k in ("cascade", "top3_mass", "matched_uniform")}
    data = read_split(root, "devtest")
    for lang, sents in data.items():
        lang_rows = {k: [None] * len(sents) for k in rows}
        for ids, lengths, y, ng, nn, features in run_batches(sents, range(len(sents)), lexicon, model, index, "cpu", 8):
            alpha = neural_weight(features, config["gate"])
            lexical = counts(ng, y)[:, 1]
            mixed = counts(mix(ng, nn, alpha[:, None]), y)[:, 1]
            route = alpha >= config["threshold"]
            mass_call = features[:, 3] <= mass_rule["threshold"]
            selections = {"cascade": (torch.where(route, mixed, lexical), route),
                          "top3_mass": (torch.where(mass_call, mixed, lexical), mass_call)}
            for method, (hit, call) in selections.items():
                for sid, h, c in zip(ids, hit.split(lengths), call.split(lengths)):
                    lang_rows[method][sid] = [len(h), h.sum().item(), c.sum().item()]
            for sid in ids:
                n, _, ng_hits, _ = archived["ngram"][lang][sid]
                _, _, mix_hits, _ = archived["learned"][lang][sid]
                _, _, cascade_hits, calls = archived["cascade"][lang][sid]
                assert lang_rows["cascade"][sid] == [n, cascade_hits, calls]
                # Uniformly assign exactly this sentence's calls without replacement.
                expected_hits = ng_hits + (calls / n) * (mix_hits - ng_hits)
                lang_rows["matched_uniform"][sid] = [n, expected_hits, calls]
        for method in rows:
            rows[method].append(lang_rows[method])
    tensors = {k: torch.tensor(v, dtype=torch.float64) for k, v in rows.items()}
    comparison = paired_intervals(tensors, tensors["cascade"])
    output = {}
    for method, t in tensors.items():
        n, h, calls = t.sum(1).T
        output[method] = {"macro_top3_error": (1 - h/n).mean().item(),
                          "macro_call_rate": (calls/n).mean().item(), **comparison[method]}
    write_json(out / "routing_controls.json",
               {"split": "FLORES-200 devtest, supplementary analysis after the original evaluation",
                "confidence_rule": mass_rule,
                "uniform": "Analytic expected hits given original cascade call count per sentence. Randomly choose exactly that many positions independent of labels; both policies call the same learned mixture.",
                "bootstrap": "Paired 2000 aligned sentence-ID draws; interval for expected difference over routing randomization, not a realized sample of a random router.",
                "methods": output})
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
