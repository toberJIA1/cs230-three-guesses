"""Matched-objective finetuning and frozen-checkpoint evaluation.

Run with the original milestone code directory (containing data/ and results/):
    python finetune.py --milestone PATH --phase train
    python finetune.py --milestone PATH --phase dev
    python finetune.py --milestone PATH --phase devtest
All four checkpoint choices are specified before either evaluation split is read.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn.functional as F


PROTOCOL = {
    "seed": 230, "steps": 512, "batch": 16, "context": 128,
    "lr": 5e-5, "betas": [0.9, 0.95], "weight_decay": 0.1, "clip_norm": 1.0,
    "rank_weight": 0.5, "temperature": 1.0,
    "selection": "Use the last step for each arm; no checkpoint or hyperparameter selection from either evaluation split.",
    "rank_loss": "CE + 0.5 * mean softplus(third-largest eligible competing logit minus target logit); BOS and UNK are not eligible for the rank term. CE includes all training targets.",
}
MODELS = ("transformer", "lstm", "ce", "ce_rank")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload, compact=False):
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=None if compact else 2, allow_nan=False)
        handle.write("\n")
    pending.replace(path)


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_model(root, weights, name, vocab_size, device):
    from train_char_model import CharTransformer, CharLSTM
    arch = "lstm" if name == "lstm" else "transformer"
    config = read_json(root / "results" / (arch + ".json"))["args"]
    if arch == "lstm":
        model = CharLSTM(vocab_size, 2 * config["d"], 2, config["dropout"])
    else:
        model = CharTransformer(vocab_size, config["d"], config["layers"],
                                config["heads"], config["block"], config["dropout"])
    model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    return model.to(device)


def rank_penalty(logits, target, bos, unk):
    # Pick the rival with detached scores, then gather its live logit for backprop.
    with torch.no_grad():
        eligible = logits.detach().clone()
        eligible[:, [bos, unk]] = -torch.inf
        indices = eligible.topk(4, dim=1).indices
        in_first_three = (indices[:, :3] == target[:, None]).any(1)
        rival = torch.where(in_first_three, indices[:, 3], indices[:, 2])
    gold_logit = logits.gather(1, target[:, None]).flatten()
    rival_logit = logits.gather(1, rival[:, None]).flatten()
    valid = (target != bos) & (target != unk)
    smooth = F.softplus(rival_logit - gold_logit)
    return (smooth * valid).sum() / valid.sum().clamp(min=1)


def train(args, stoi, device):
    p = PROTOCOL
    checkpoint = args.milestone / "results/transformer.pt"
    protocol = dict(p, start_sha256=file_sha256(checkpoint), torch=str(torch.__version__),
                    device=str(device), train_sha256=file_sha256(args.milestone / "data/train.txt"),
                    sampled_targets=p["batch"] * p["context"] * p["steps"])
    write_json(args.output / "results/finetune_protocol.json", protocol)
    text = (args.milestone / "data/train.txt").read_text(encoding="utf-8")
    unk, bos = stoi["�"], stoi["\n"]
    corpus = torch.tensor([stoi.get(c, unk) for c in text], dtype=torch.long)
    generator = torch.Generator(device="cpu").manual_seed(p["seed"])
    # Store positions once so both objectives receive identical windows in order.
    starts = torch.randint(len(corpus) - p["context"], (p["steps"], p["batch"]), generator=generator)
    positions = torch.arange(p["context"] + 1)
    result = dict(protocol=protocol, arms={})
    for arm in ("ce", "ce_rank"):
        model = load_model(args.milestone, checkpoint, "transformer", len(stoi), device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=p["lr"], betas=tuple(p["betas"]),
                                      weight_decay=p["weight_decay"])
        torch.manual_seed(p["seed"])
        if device.type == "mps":
            torch.mps.manual_seed(p["seed"])
        start = time.perf_counter()
        log = []
        for step, offsets in enumerate(starts, start=1):
            batch = corpus[offsets[:, None] + positions].to(device)
            y = batch[:, 1:].reshape(-1)
            logits = model(batch[:, :-1]).reshape(-1, len(stoi))
            ce = F.cross_entropy(logits, y)
            auxiliary = rank_penalty(logits, y, bos, unk) if arm == "ce_rank" else None
            loss = ce if auxiliary is None else ce + p["rank_weight"] * auxiliary
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), p["clip_norm"])
            optimizer.step()
            if step == 1 or step % 64 == 0:
                entry = {"step": step, "ce": ce.item(), "objective": loss.item()}
                if auxiliary is not None:
                    entry["rank_penalty"] = auxiliary.item()
                log.append(entry)
                print(arm, entry, flush=True)
        weights = args.output / "checkpoints" / (arm + ".pt")
        temporary = weights.with_suffix(".pt.tmp")
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, temporary)
        temporary.replace(weights)
        result["arms"][arm] = {"log": log, "seconds": time.perf_counter() - start,
                                "checkpoint_sha256": file_sha256(weights)}
        write_json(args.output / "results/finetune_training.json", result)


@torch.inference_mode()
def evaluate_language(model, sentences, stoi, device):
    bos, unk = stoi["\n"], stoi["�"]
    if any(len(sentence) > 512 for sentence in sentences):
        raise ValueError("Evaluation contains a sentence longer than the supported context.")
    lengths = [len(s) for s in sentences]
    order = sorted(range(len(sentences)), key=lengths.__getitem__)
    rows = [None] * len(sentences)
    for offset in range(0, len(order), 24):
        ids = order[offset:offset + 24]
        longest = lengths[ids[-1]]
        if longest == 0:
            for idx in ids:
                rows[idx] = [0, 0, 0]
            continue
        x = torch.full((len(ids), longest), bos, dtype=torch.long)
        y = torch.full_like(x, -1)
        for i, idx in enumerate(ids):
            n = lengths[idx]
            tokens = torch.tensor([stoi.get(c, unk) for c in sentences[idx]], dtype=torch.long)
            y[i, :n] = tokens
            if n > 1:
                x[i, 1:n] = tokens[:-1]
        logits = model(x.to(device))
        logits[:, :, [unk, bos]] = -torch.inf
        top = logits.topk(3, dim=-1).indices
        hits = top == y.to(device).unsqueeze(-1)
        hit1 = hits[:, :, 0].sum(1).tolist()
        hit3 = hits.any(2).sum(1).tolist()
        for idx, one, three in zip(ids, hit1, hit3):
            rows[idx] = [lengths[idx], one, three]
    n, one, three = map(sum, zip(*rows))
    return {"n": n, "hits1": one, "hits3": three,
            "top1_err": 1 - one / n, "top3_err": 1 - three / n}, rows


def paired_interval(per_sentence, left, right):
    # Resample aligned sentence IDs synchronously across languages and models.
    by_lang = {}
    for lang, a in per_sentence[left].items():
        b = per_sentence[right][lang]
        assert [x[0] for x in a] == [x[0] for x in b]
        by_lang[lang] = [(x[0], y[2] - x[2]) for x, y in zip(a, b)]
    m = len(next(iter(by_lang.values())))
    assert all(len(rows) == m for rows in by_lang.values())
    rng = random.Random(230)
    estimates = []
    for _ in range(1000):
        ids = rng.choices(range(m), k=m)
        total = 0.0
        for rows in by_lang.values():
            n, hit_diff = map(sum, zip(*(rows[i] for i in ids)))
            total += hit_diff / n
        estimates.append(total / len(by_lang))
    estimates.sort()
    return {"left": left, "right": right, "difference": "macro top3 error (left minus right)",
            "resamples": 1000, "seed": 230, "ci95": [estimates[24], estimates[974]]}


def evaluate(args, stoi, device):
    trained = read_json(args.output / "results/finetune_training.json")
    split = args.milestone / "data/flores" / args.phase
    sentences = {p.stem: p.read_text(encoding="utf-8").splitlines() for p in sorted(split.glob("*.txt"))}
    if not sentences:
        raise ValueError(f"Missing FLORES sentences in {split}")
    result = {"split": args.phase, "models": {}, "row_fields": ["characters", "top1_hits", "top3_hits"]}
    per_sentence = {}
    for name in MODELS:
        if name in ("ce", "ce_rank"):
            weights = args.output / "checkpoints" / (name + ".pt")
            assert file_sha256(weights) == trained["arms"][name]["checkpoint_sha256"]
        else:
            weights = args.milestone / "results" / (name + ".pt")
        model = load_model(args.milestone, weights, name, len(stoi), device).eval()
        langs = {}
        per_sentence[name] = {}
        for lang, lines in sentences.items():
            langs[lang], per_sentence[name][lang] = evaluate_language(model, lines, stoi, device)
        summary = {"macro_" + key: sum(v[key] for v in langs.values()) / len(langs)
                   for key in ("top1_err", "top3_err")}
        print(args.phase, name, summary, flush=True)
        result["models"][name] = dict(summary, languages=langs, checkpoint_sha256=file_sha256(weights))
    result["paired_interval"] = paired_interval(per_sentence, "ce_rank", "ce")
    result["sentence_count_file"] = "finetune_" + args.phase + "_sentences.json"
    write_json(args.output / "results" / result["sentence_count_file"], per_sentence, compact=True)
    write_json(args.output / "results" / ("finetune_" + args.phase + ".json"), result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--milestone", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--phase", choices=("train", "dev", "devtest"), required=True)
    ap.add_argument("--device", choices=("mps", "cuda", "cpu"), default=None)
    args = ap.parse_args()
    args.milestone = args.milestone.resolve()
    sys.path.insert(0, str(args.milestone))
    vocab = read_json(args.milestone / "data/vocab.json")
    stoi = {c: i for i, c in enumerate(vocab)}
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else
                                          "mps" if torch.backends.mps.is_available() else "cpu"))
    (args.output / "results").mkdir(exist_ok=True, parents=True)
    (args.output / "checkpoints").mkdir(exist_ok=True, parents=True)
    print(f"phase={args.phase} device={device}", flush=True)
    if args.phase == "train":
        train(args, stoi, device)
    else:
        evaluate(args, stoi, device)


if __name__ == "__main__":
    main()
