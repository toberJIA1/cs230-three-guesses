"""Prepare fresh web and command streams with the original Unicode vocabulary."""
import argparse
from array import array
import collections
import concurrent.futures
import hashlib
import json
import lzma
from pathlib import Path
import sys
import tarfile
import unicodedata
import urllib.request

from prepare_massive import LOCALES, SOURCE_SHA256


def digest(path):
    with path.open("rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def write_stream(path, rows, index):
    buf = array("H", [0])
    for s in rows:
        buf.extend(index.get(c, 1) for c in s)
        buf.append(0)
    if sys.byteorder != "little":
        buf.byteswap()
    with path.open("wb") as f:
        buf.tofile(f)
    return dict(tokens=len(buf), rows=len(rows), sha256=digest(path))


def stream_web(lang, blocked, normalizer, target, template):
    url = template.format(lang)
    request = urllib.request.Request(url, headers={"User-Agent": "CS230 academic research",
                                                  "Range": "bytes=0-67108863"})
    seen = set()
    rows = []
    n = 0
    with urllib.request.urlopen(request, timeout=90) as response, lzma.open(response, "rt", encoding="utf8") as f:
        for line in f:
            s = normalizer(line)
            if len(s) < 20:
                continue
            k = key(s)
            if k in blocked or k in seen:
                continue
            rows.append(s)
            seen.add(k)
            n += len(s) + 1
            if n >= target:
                return rows
    raise ValueError(f"{lang}: insufficient data within the compressed prefix")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "phrases", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--chars-per-locale", type=int, default=10_000_000)
    args = parser.parse_args()
    sys.path.insert(0, str(args.root.resolve()))
    from prepare_data import clean, CC100_URL
    if digest(args.archive) != SOURCE_SHA256:
        raise ValueError("Wrong MASSIVE version")
    args.out.mkdir(exist_ok=True, parents=True)
    index = {c:i for i,c in enumerate(json.loads((args.root/"data/vocab.json").read_text()))}
    old = {key(s) for s in (args.root/"data/train.txt").read_text().splitlines()}
    forbidden = {key(s) for s in args.phrases.read_text().splitlines()}
    for p in (args.root/"data/flores").glob("*/*.txt"):
        forbidden.update(key(s) for s in p.read_text().splitlines())
    by_lang = {}
    with tarfile.open(args.archive) as tar:
        for lang, loc in LOCALES.items():
            with tar.extractfile(f"1.0/data/{loc}.jsonl") as stream:
                rows = [json.loads(line) for line in stream]
            by_lang[lang] = {int(r["id"]):(r["partition"],clean(r["utt"])) for r in rows}
            if len(rows) != len(by_lang[lang]):
                raise ValueError("Repeated command ID")
            forbidden.update(key(s) for part,s in by_lang[lang].values() if part in ("dev","test"))
    ids = {i for i,(part,s) in by_lang["en"].items() if part=="train"}
    if any({i for i,(p,s) in data.items() if p=="train"} != ids for data in by_lang.values()):
        raise ValueError("Misaligned command split")
    ids = sorted(i for i in ids if all(row[i][1] and key(row[i][1]) not in forbidden for row in by_lang.values()))
    web_blocked = old | forbidden | {key(row[i][1]) for row in by_lang.values() for i in ids}
    manifest = dict(cc100=CC100_URL, massive_sha256=SOURCE_SHA256, chars_per_locale=args.chars_per_locale,
                    vocabulary_sha256=digest(args.root/"data/vocab.json"), york_sha256=digest(args.phrases),
                    command_train_aligned_ids=ids, languages={},
                    train_input_format="little-endian uint16; 0 separates lines, 1 is unknown",
                    unicode_version=unicodedata.unidata_version)
    def prepare(lang):
        rows = stream_web(lang, web_blocked, clean, args.chars_per_locale, CC100_URL)
        result = dict(web=write_stream(args.out/f"{lang}.web.u16", rows, index),
                      command=write_stream(args.out/f"{lang}.command.u16",
                        [by_lang[lang][i][1] for i in ids],index))
        print(lang, result["web"],flush=True)
        return lang,result
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for lang,result in pool.map(prepare, LOCALES):
            manifest["languages"][lang] = result
    (args.out/"manifest.json").write_text(json.dumps(manifest,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    main()
