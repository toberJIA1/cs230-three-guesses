"""Baseline: character n-gram model that keeps upper and lower case.

Interpolated character 7-gram + word-prefix model, mixed with fixed 60/40 weights.
Trained on data/train.txt, evaluated on FLORES-200 dev (held out).

Usage:  python ngram_baseline.py            -> results/ngram.json
"""
import argparse
import json
import os
import time

ORDER = 7          # 7-gram: context of up to 6 previous characters
MAX_WORD = 20      # longest word prefix the prefix model stores
W_NGRAM, W_PREFIX = 0.6, 0.4


def train(text):
    counts = [dict() for _ in range(ORDER)]  # counts[k][context of length k] -> {char: count}
    for i in range(1, len(text)):
        c = text[i]
        for k in range(ORDER):
            if i - k < 0:
                break
            ctx = text[i - k:i]
            d = counts[k].get(ctx)
            if d is None:
                d = counts[k][ctx] = {}
            d[c] = d.get(c, 0) + 1
            if ctx.startswith("\n") and k > 0:  # context reaches the sentence start: stop
                break
    tables = [{ctx: (sum(d.values()), d) for ctx, d in level.items()} for level in counts]
    unigram_top = sorted((x for x in counts[0][""].items() if x[0] != "\n"), key=lambda x: -x[1])[:3]

    prefixes = {}
    for word in text.split():
        if len(word) > MAX_WORD:
            continue
        for i in range(1, len(word) + 1):
            nxt = word[i] if i < len(word) else " "
            d = prefixes.setdefault(word[:i], {})
            d[nxt] = d.get(nxt, 0) + 1
    prefixes = {p: (sum(d.values()), d) for p, d in prefixes.items()}
    return tables, [c for c, _ in unigram_top], prefixes


def predict(ctx, tables, unigram_top, prefixes):
    # n-gram part: interpolate every order whose context was seen, weight 2^k
    found = []
    for k in range(ORDER):
        if k > len(ctx):
            break
        hit = tables[k].get(ctx[len(ctx) - k:] if k else "")
        if hit:
            found.append((2.0 ** k, hit))
    z = sum(w for w, _ in found)
    cands = set(unigram_top)
    for _, (_, d) in found[1:]:
        cands.update(d)
    word = ctx.split()[-1] if ctx and not ctx[-1].isspace() and ctx.split() else ""
    pf = prefixes.get(word) if 0 < len(word) <= MAX_WORD else None
    if pf:
        cands.update(pf[1])
    cands.discard("\n")
    scores = {}
    for c in cands:
        p = sum(w * d.get(c, 0) / tot for w, (tot, d) in found) / z
        if pf:
            p = W_NGRAM * p + W_PREFIX * pf[1].get(c, 0) / pf[0]
        scores[c] = p
    return sorted(scores, key=scores.get, reverse=True)[:3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--split", default="dev")
    args = ap.parse_args()
    text = open(os.path.join(args.data_dir, "train.txt"), encoding="utf-8").read()
    t0 = time.time()
    tables, unigram_top, prefixes = train(text)
    print(f"trained in {time.time() - t0:.0f}s")

    res = {"method": "ngram_7gram_prefix_60_40", "split": args.split, "languages": {}}
    fdir = os.path.join(args.data_dir, "flores", args.split)
    total_time, total_n = 0.0, 0
    for fn in sorted(os.listdir(fdir)):
        lang = fn[:-4]
        n = top1 = top3 = 0
        for sent in open(os.path.join(fdir, fn), encoding="utf-8").read().splitlines():
            s = "\n" + sent
            for i in range(1, len(s)):
                t = time.perf_counter()
                guess = predict(s[max(0, i - 40):i], tables, unigram_top, prefixes)
                total_time += time.perf_counter() - t
                n += 1
                top1 += bool(guess) and guess[0] == s[i]
                top3 += s[i] in guess
        total_n += n
        res["languages"][lang] = {"n": n, "top1_err": 1 - top1 / n, "top3_err": 1 - top3 / n}
        print(lang, res["languages"][lang])
    langs = res["languages"].values()
    res["macro_top3_err"] = sum(v["top3_err"] for v in langs) / len(res["languages"])
    res["macro_top1_err"] = sum(v["top1_err"] for v in langs) / len(res["languages"])
    res["latency_ms_per_step"] = 1000 * total_time / total_n
    res["device"] = "cpu (pure Python)"
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/ngram.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "languages"}, indent=2))


if __name__ == "__main__":
    main()
