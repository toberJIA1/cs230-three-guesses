"""Fit a cheap router to the observed top-3 benefit of calling the frozen mixture.

From the project root:
  python code/benefit_router.py --root baseline --results results --cache /tmp/router-cache
  python code/benefit_router.py --root baseline --results results --cache /tmp/router-cache --phrases /tmp/phrases2.txt

Per-language cache entries are atomic and scored on one CPU thread by default.
The pre-existing FLORES and York evaluations make this a secondary, exploratory comparison.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import torch
from torch import nn

from hybrid import FEATURES, Lexicon, counts, get_model, mix, neural_weight, read_split, run_batches, write_json
from routing_controls import paired_intervals
from typing_transfer import SOURCE, verified_bytes


SPEC = {
    "seed": 23017, "width": 16, "activation": "tanh", "loss": "equal-language weighted squared error",
    "epochs": 20, "batch": 4096, "learning_rate": 0.003, "optimizer": "Adam",
    "training_label": "Indicator of top-3 hit for frozen learned mixture minus indicator of top-3 hit for normalized count model",
    "features": FEATURES, "fit_ids": "FLORES dev zero-based IDs modulo five in {0,1,2}",
    "selection_ids": "FLORES dev zero-based IDs modulo five in {3,4}",
    "selection": "Without reading selection targets to score accuracy, choose the score cutoff that most closely matches the original cascade's macro call rate. Keep ties together.",
    "evaluation": "Secondary exploratory study after the original FLORES devtest and English phrase results were available. No retuning after score inspection.",
    "uncertainty": "2,000 paired sentence-ID bootstrap draws with seed 230. All languages use common IDs.",
}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_model(chunks):
    torch.manual_seed(SPEC["seed"])
    x = torch.cat([v["features"] for v in chunks])
    # Tensor columns are count top1/top3 hits then mixture top1/top3 hits.
    d = torch.cat([v["hits"][:, 3].float() - v["hits"][:, 1].float() for v in chunks])
    weights = torch.cat([torch.full((len(v["hits"]),), 1 / (len(v["hits"]) * len(chunks)))
                         for v in chunks])
    mean = (x * weights[:, None]).sum(0)
    scale = ((x - mean).square() * weights[:, None]).sum(0).sqrt().clamp(min=1e-6)
    x = (x - mean) / scale
    weights *= len(x)
    net = nn.Sequential(nn.Linear(4, SPEC["width"]), nn.Tanh(), nn.Linear(SPEC["width"], 1))
    opt = torch.optim.Adam(net.parameters(), lr=SPEC["learning_rate"])
    shuffle = torch.Generator().manual_seed(SPEC["seed"])
    history = []
    for epoch in range(SPEC["epochs"]):
        for ids in torch.randperm(len(x), generator=shuffle).split(SPEC["batch"]):
            pred = net(x[ids]).flatten()
            loss = (weights[ids] * (pred - d[ids]).square()).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.inference_mode():
            history.append(float((weights * (net(x).flatten() - d).square()).mean()))
    model = {"mean": mean.tolist(), "std": scale.tolist(),
             "parameters": {name: p.tolist() for name, p in net.state_dict().items()},
             "n_parameters": sum(t.numel() for t in net.parameters()), "train_mse_by_epoch": history,
             "fit_positions": len(x), "gains": int((d == 1).sum()), "losses": int((d == -1).sum()),
             "ties": int((d == 0).sum())}
    return model


def make_scorer(fit):
    mean, scale = torch.tensor(fit["mean"]), torch.tensor(fit["std"])
    net = nn.Sequential(nn.Linear(4, SPEC["width"]), nn.Tanh(), nn.Linear(SPEC["width"], 1))
    net.load_state_dict({name: torch.tensor(value) for name, value in fit["parameters"].items()})
    net.eval()

    @torch.inference_mode()
    def predict(x):
        return net((x - mean) / scale).flatten()
    return predict


@torch.inference_mode()
def features_for_decision(texts, ids, lexicon):
    features = []
    for i in ids:
        s = texts[i]
        tmp = torch.empty((len(s), lexicon.size))
        f = torch.empty((len(s), 4))
        lexicon.sentence(s, tmp, f)
        features.append(f)
    return {"features": torch.cat(features)}


@torch.inference_mode()
def experts_for_evaluation(texts, ids, lexicon, model, index, config):
    per_id = {}
    for group, lengths, y, ng, neural, features in run_batches(texts, ids, lexicon, model, index, "cpu", 8):
        alpha = neural_weight(features, config["gate"])
        hits = torch.cat([counts(ng, y), counts(mix(ng, neural, alpha[:, None]), y)], 1)
        for sid, f, h in zip(group, features.split(lengths), hits.split(lengths)):
            per_id[sid] = (f, h)
    return {"ids": ids, "lengths": [len(texts[i]) for i in ids],
            "features": torch.cat([per_id[i][0] for i in ids]),
            "hits": torch.cat([per_id[i][1] for i in ids])}


def datum(language, phase, texts, ids, cache, lexicon, transformer, index, config, inputs_signature):
    content = "\n".join(texts[i] for i in ids).encode("utf-8")
    key = hashlib.sha256(inputs_signature.encode() + content).hexdigest()[:20]
    path = cache / f"{phase}_{language}_{key}.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True)
    if phase == "selection":
        sample = features_for_decision(texts, ids, lexicon)
    else:
        sample = experts_for_evaluation(texts, ids, lexicon, transformer, index, config)
    with tempfile.NamedTemporaryFile(dir=cache, suffix=".tmp", delete=False) as f:
        pending = Path(f.name)
    torch.save(sample, pending)
    pending.replace(path)
    print(f"cached {phase} {language}", flush=True)
    return sample


def choose_cutoff(datasets, predict, budget):
    scores = [predict(v["features"]) for v in datasets]
    weights = torch.cat([torch.full((len(s),), 1 / (len(scores) * len(s)), dtype=torch.float64) for s in scores])
    sorted_scores, order = torch.cat(scores).sort(descending=True)
    cumulative = weights[order].cumsum(0)
    end = torch.ones(len(order), dtype=torch.bool)
    end[:-1] = sorted_scores[1:] != sorted_scores[:-1]
    candidates = torch.where(end)[0]
    idx = candidates[(cumulative[candidates] - budget).abs().argmin()]
    return {"threshold": sorted_scores[idx].item(), "target_macro_call_rate": budget,
            "selection_macro_call_rate": cumulative[idx].item(), "comparison": "call if score >= threshold"}


@torch.inference_mode()
def evaluate(datasets, predict, gate, cutoff, mass_threshold):
    rows = {k: [] for k in ("benefit", "original", "mass", "matched_uniform", "ngram", "learned")}
    for data in datasets.values():
        f, hits = data["features"], data["hits"]
        calls = {"benefit": predict(f) >= cutoff,
                 "original": neural_weight(f, gate["gate"]) >= gate["threshold"],
                 "mass": f[:, 3] <= mass_threshold,
                 "ngram": torch.zeros(len(f), dtype=torch.bool), "learned": torch.ones(len(f), dtype=torch.bool)}
        for name, called in calls.items():
            choices = torch.where(called[:, None], hits[:, 2:], hits[:, :2])
            values = torch.cat((torch.ones_like(called[:, None]), choices, called[:, None]), dim=1)
            rows[name].append(torch.stack([phrase.sum(0) for phrase in values.split(data["lengths"])]).double())
        # Same expected budget as the benefit policy *separately within each sentence*.
        ng, learned, selected = (rows[k][-1] for k in ("ngram", "learned", "benefit"))
        random = selected.clone()
        random[:, 1:3] = ng[:, 1:3] + (selected[:, 3:4] / selected[:, :1]) * (learned[:, 1:3] - ng[:, 1:3])
        rows["matched_uniform"].append(random)
    table = {k: torch.stack(v) for k, v in rows.items()}
    counts_for_bootstrap = {key: t[:, :, [0, 2, 3]] for key, t in table.items()}
    ci = paired_intervals(counts_for_bootstrap, counts_for_bootstrap["benefit"])
    output = {}
    for key, t in table.items():
        n, h1, h3, calls = t.sum(1).T
        output[key] = {"top3_error": float((1 - h3/n).mean()), "top1_error": float((1-h1/n).mean()),
                       "macro_calls": float((calls/n).mean()), "positions": int(n.sum()), "calls_pooled": int(calls.sum()),
                       "by_language": {lang: {"top3_error": float(1-h3[i]/n[i]), "call_rate": float(calls[i]/n[i])}
                                       for i, lang in enumerate(datasets)},
                       "benefit_fewer_misses_per_1000": ci[key]["cascade_fewer_misses_per_1000"],
                       "paired_ci95": ci[key]["ci95"]}
    compact = {k: dict(zip(datasets, t.to(torch.int64).tolist())) for k, t in table.items() if k != "matched_uniform"}
    return output, {"columns": ["n", "hits1", "hits3", "calls"], "methods": compact}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--phrases", type=Path, help="Optional original York phrases2.txt")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    out = args.results
    out.mkdir(exist_ok=True, parents=True)
    args.cache.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(args.threads)
    write_json(out/"benefit_router_protocol.json", SPEC)
    gate = json.loads((out/"hybrid_frozen.json").read_text())
    rule = json.loads((out/"routing_control_rule.json").read_text())
    vocab = json.loads((args.root/"data/vocab.json").read_text())
    index = {c: i for i, c in enumerate(vocab)}
    train = (args.root/"data/train.txt").read_text(encoding="utf-8")
    lexicon = Lexicon(train, vocab)
    transformer = get_model(args.root, len(vocab))
    hashes = {p.name: file_hash(p) for p in [
        args.root/"results/transformer.pt", args.root/"data/train.txt", args.root/"data/vocab.json",
        out/"hybrid_frozen.json", Path(__file__).with_name("hybrid.py"), Path(__file__).with_name("lexicon.cpp"),
        Path(__file__)]}
    signature = json.dumps(hashes, sort_keys=True)
    def extract(split, phase):
        result = {}
        for lang, texts in split.items():
            ids = list(range(len(texts)))
            if phase in ("fit", "selection"):
                ids = [i for i in ids if (i % 5 < 3) == (phase == "fit")]
            result[lang] = datum(lang, phase, texts, ids, args.cache, lexicon, transformer, index, gate, signature)
        return result

    dev = read_split(args.root, "dev")
    training = extract(dev, "fit")
    fit = fit_model(list(training.values()))
    del training
    predict = make_scorer(fit)
    selected = choose_cutoff(list(extract(dev, "selection").values()), predict, rule["target_call_rate"])
    write_json(out/"benefit_router_frozen.json", {"model": fit, "decision": selected, "input_hashes": hashes})
    print("Decision frozen", selected, flush=True)
    test = extract(read_split(args.root, "devtest"), "devtest")
    result, rows = evaluate(test, predict, gate, selected["threshold"], rule["threshold"])
    archive = json.loads((out/"hybrid_devtest_sentences.json").read_text())["rows"]
    for method, name in (("ngram","ngram"), ("learned","learned"), ("original","cascade")):
        assert rows["methods"][method] == archive[name]
    existing_mass = json.loads((out/"routing_controls.json").read_text())["methods"]["top3_mass"]
    assert abs(result["mass"]["top3_error"]-existing_mass["macro_top3_error"]) < 1e-12
    assert abs(result["mass"]["macro_calls"]-existing_mass["macro_call_rate"]) < 1e-12
    summary = {"protocol": SPEC, "decision": selected, "fit_positions":fit["fit_positions"], "flores_devtest":result}
    write_json(out/"benefit_router_sentences.json", rows)
    if args.phrases:
        raw = verified_bytes(args.phrases, SOURCE["source_sha256"]).decode("ascii").splitlines()
        train_lines = set(train.splitlines())
        phrases = [s for s in dict.fromkeys(raw) if s and s not in train_lines]
        york_data = extract({"en": phrases}, "york")
        summary["york"], _ = evaluate(york_data, predict, gate, selected["threshold"], rule["threshold"])
    write_json(out/"benefit_router.json", summary)
    for corpus in ("flores_devtest", "york"):
        for method, s in summary.get(corpus, {}).items():
            print(corpus, method, s["top3_error"], s["macro_calls"], s["benefit_fewer_misses_per_1000"], s["paired_ci95"])


if __name__ == "__main__":
    main()
