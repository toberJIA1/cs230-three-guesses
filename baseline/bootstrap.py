"""Paired bootstrap over FLORES-200 dev sentences: is a model's top-3 error really lower than another's?

Step 1 (per-sentence hits, saved so they are computed only once):
  python bootstrap.py --dump ngram          -> results/persent_ngram.json
  python bootstrap.py --dump transformer    -> results/persent_transformer.json   (uses results/transformer.pt)
  python bootstrap.py --dump lstm           -> results/persent_lstm.json          (uses results/lstm.pt)
Step 2 (compare two systems):
  python bootstrap.py --compare transformer ngram   -> results/bootstrap_transformer_vs_ngram.json

FLORES-200 sentences are aligned across languages, so one resample picks the same sentence ids in
every language. The macro error of a resample is the mean over languages of misses / positions.
"""
import argparse
import json
import os
import random

import torch

import ngram_baseline as ng
import train_char_model as tcm

DATA = "data"


def flores(split="dev"):
    fdir = os.path.join(DATA, "flores", split)
    return {fn[:-4]: open(os.path.join(fdir, fn), encoding="utf-8").read().splitlines()
            for fn in sorted(os.listdir(fdir))}


def dump_ngram():
    text = open(os.path.join(DATA, "train.txt"), encoding="utf-8").read()
    tables, unigram_top, prefixes = ng.train(text)
    out = {}
    for lang, sents in flores().items():
        rows = []
        for sent in sents:
            s = "\n" + sent
            hit = 0
            for i in range(1, len(s)):  # same loop as ngram_baseline.main
                hit += s[i] in ng.predict(s[max(0, i - 40):i], tables, unigram_top, prefixes)
            rows.append([len(s) - 1, hit])
        out[lang] = rows
        print(lang, flush=True)
    return out


@torch.no_grad()
def dump_neural(arch):
    res = json.load(open(f"results/{arch}.json"))
    a = argparse.Namespace(**res["args"])
    vocab = json.load(open(os.path.join(DATA, "vocab.json"), encoding="utf-8"))
    stoi = {ch: i for i, ch in enumerate(vocab)}
    unk = stoi["�"]
    if arch == "transformer":
        model = tcm.CharTransformer(len(vocab), a.d, a.layers, a.heads, a.block, a.dropout)
    else:
        model = tcm.CharLSTM(len(vocab), a.d * 2, 2, a.dropout)
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    model.load_state_dict(torch.load(f"results/{arch}.pt", map_location="cpu"))
    model.to(device).eval()
    out = {}
    for lang, sents in flores().items():  # same batching and masking as train_char_model.evaluate
        rows = []
        for i in range(0, len(sents), 64):
            seqs = [[stoi["\n"]] + [stoi.get(ch, unk) for ch in s] for s in sents[i:i + 64]]
            seqs = [s[:a.block + 1] for s in seqs]
            L = max(len(s) for s in seqs)
            x = torch.full((len(seqs), L - 1), stoi["\n"], dtype=torch.long)
            y = torch.full((len(seqs), L - 1), -1, dtype=torch.long)
            for j, s in enumerate(seqs):
                x[j, :len(s) - 1] = torch.tensor(s[:-1])
                y[j, :len(s) - 1] = torch.tensor(s[1:])
            x, y = x.to(device), y.to(device)
            logits = model(x).float()
            logits[..., unk] = -1e9
            logits[..., stoi["\n"]] = -1e9
            pred = logits.topk(3, dim=-1).indices
            mask, ok = y >= 0, y != unk
            hit = ((pred == y.unsqueeze(-1)).any(-1) & mask & ok).sum(1).tolist()
            rows += [[n, h] for n, h in zip(mask.sum(1).tolist(), hit)]
        out[lang] = rows
        print(lang, flush=True)
    return out


def macro_err(d, idx):
    errs = []
    for rows in d.values():
        n = sum(rows[i][0] for i in idx)
        h = sum(rows[i][1] for i in idx)
        errs.append(1 - h / n)
    return sum(errs) / len(errs)


def compare(a, b, resamples, seed):
    da, db = (json.load(open(f"results/persent_{k}.json")) for k in (a, b))
    m = len(next(iter(da.values())))
    full = list(range(m))
    diff = macro_err(da, full) - macro_err(db, full)
    rng = random.Random(seed)
    diffs = []
    for _ in range(resamples):
        idx = [rng.randrange(m) for _ in range(m)]
        diffs.append(macro_err(da, idx) - macro_err(db, idx))
    diffs.sort()
    return {"a": a, "b": b, "sentences": m, "resamples": resamples,
            "macro_top3_err_a": macro_err(da, full), "macro_top3_err_b": macro_err(db, full),
            "diff_a_minus_b": diff,
            "ci95": [diffs[int(0.025 * resamples)], diffs[int(0.975 * resamples) - 1]],
            "p_a_not_better": sum(x >= 0 for x in diffs) / resamples}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", choices=["ngram", "transformer", "lstm"])
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.dump:
        out = dump_ngram() if args.dump == "ngram" else dump_neural(args.dump)
        json.dump(out, open(f"results/persent_{args.dump}.json", "w"))
        macro = sum(1 - sum(h for _, h in r) / sum(n for n, _ in r) for r in out.values()) / len(out)
        print(f"{args.dump}: macro top-3 error from per-sentence hits = {macro:.6f}")
    if args.compare:
        a, b = args.compare
        res = compare(a, b, args.resamples, args.seed)
        json.dump(res, open(f"results/bootstrap_{a}_vs_{b}.json", "w"), indent=2)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
