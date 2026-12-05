"""Download and preprocess the milestone data.

Train: the first N characters of CC-100 for each language (streamed, no full download).
Dev / devtest: FLORES-200 (held out, never used for training).

Usage:  python prepare_data.py --chars_per_lang 1000000
Output: data/train.txt, data/flores/{dev,devtest}/<lang>.txt, data/vocab.json, data/stats.json
"""
import argparse
import collections
import json
import lzma
import os
import random
import tarfile
import unicodedata
import ssl
import urllib.request

try:  # macOS Pythons often lack root certificates; use certifi's bundle when available
    import certifi
    _ctx = ssl.create_default_context(cafile=certifi.where())
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.HTTPSHandler(context=_ctx)))
except ImportError:
    pass

# CC-100 code -> FLORES-200 code
LANGS = {
    "en": "eng_Latn", "de": "deu_Latn", "fr": "fra_Latn", "es": "spa_Latn",
    "ru": "rus_Cyrl", "ar": "arb_Arab", "hi": "hin_Deva",
    "zh-Hans": "zho_Hans", "ja": "jpn_Jpan", "ko": "kor_Hang",
}
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
CC100_URL = "https://data.statmt.org/cc-100/{}.txt.xz"
BOS = "\n"      # every sentence starts after a newline; also the line separator
UNK = "�"  # characters outside the output vocabulary map to this symbol
DROP = {"Cc", "Cs", "Co", "Cn"}  # control, surrogate, private-use, unassigned


def clean(s):
    s = unicodedata.normalize("NFC", s).replace("\t", " ")
    return "".join(ch for ch in s if unicodedata.category(ch) not in DROP).strip()


def get_flores(data_dir):
    path = os.path.join(data_dir, "flores200_dataset.tar.gz")
    if not os.path.exists(path):
        print("downloading FLORES-200 ...")
        urllib.request.urlretrieve(FLORES_URL, path)
    out = {"dev": {}, "devtest": {}}
    with tarfile.open(path) as tar:
        names = tar.getnames()
        for split in out:
            for lang, code in LANGS.items():
                member = next(n for n in names if n.endswith(f"/{split}/{code}.{split}"))
                text = tar.extractfile(member).read().decode("utf-8")
                out[split][lang] = [clean(l) for l in text.splitlines() if clean(l)]
    return out


def stream_cc100(lang, n_chars, banned):
    """Read lines from the start of the CC-100 file until n_chars characters are kept."""
    req = urllib.request.Request(CC100_URL.format(lang), headers={"User-Agent": "Mozilla/5.0"})
    dec, buf, lines, total = lzma.LZMADecompressor(), b"", [], 0
    with urllib.request.urlopen(req, timeout=120) as r:
        while total < n_chars:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            buf += dec.decompress(chunk)
            *full, buf = buf.split(b"\n")
            for raw in full:
                line = clean(raw.decode("utf-8", "ignore"))
                if len(line) < 20 or line in banned:  # skip tiny lines and any test overlap
                    continue
                lines.append(line)
                total += len(line) + 1
                if total >= n_chars:
                    break
    return lines


def coverage_size(counter, frac):
    total, run = sum(counter.values()), 0
    for i, (_, c) in enumerate(counter.most_common(), 1):
        run += c
        if run >= frac * total:
            return i
    return len(counter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars_per_lang", type=int, default=1_000_000)
    ap.add_argument("--coverage", type=float, default=0.999)
    ap.add_argument("--data_dir", default="data")
    args = ap.parse_args()
    os.makedirs(args.data_dir, exist_ok=True)

    flores = get_flores(args.data_dir)
    for split, per_lang in flores.items():
        os.makedirs(os.path.join(args.data_dir, "flores", split), exist_ok=True)
        for lang, lines in per_lang.items():
            with open(os.path.join(args.data_dir, "flores", split, f"{lang}.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
    banned = {l for per_lang in flores.values() for lines in per_lang.values() for l in lines}

    all_lines, stats, total_counter = [], {"languages": {}}, collections.Counter()
    for lang in LANGS:
        print(f"streaming CC-100 [{lang}] ...")
        lines = stream_cc100(lang, args.chars_per_lang, banned)
        c = collections.Counter("".join(lines))
        total_counter.update(c)
        stats["languages"][lang] = {
            "train_lines": len(lines), "train_chars": sum(c.values()),
            "unique_chars": len(c), "chars_for_99.9pct": coverage_size(c, 0.999),
        }
        all_lines += [(lang, l) for l in lines]

    # output vocabulary: most frequent characters covering --coverage of training text
    k = coverage_size(total_counter, args.coverage)
    vocab = [BOS, UNK] + [ch for ch, _ in total_counter.most_common(k) if ch not in (BOS, UNK)]
    vset = set(vocab)
    stats["vocab_size"] = len(vocab)
    stats["total_unique_chars"] = len(total_counter)
    for lang in LANGS:
        dev = "".join(flores["dev"][lang])
        stats["languages"][lang]["dev_sentences"] = len(flores["dev"][lang])
        stats["languages"][lang]["devtest_sentences"] = len(flores["devtest"][lang])
        stats["languages"][lang]["dev_oov_rate"] = sum(ch not in vset for ch in dev) / max(1, len(dev))

    random.seed(0)
    random.shuffle(all_lines)
    with open(os.path.join(args.data_dir, "train.txt"), "w", encoding="utf-8") as f:
        f.write(BOS + BOS.join(l for _, l in all_lines) + BOS)
    with open(os.path.join(args.data_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    with open(os.path.join(args.data_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
