"""Count English first-character case in the training and three evaluation domains."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from locale_model import LOCALES


def audit(lines):
    counts = Counter("upper" if t[0].isupper() else "lower" if t[0].islower() else "other"
                     for t in lines)
    return {"texts": len(lines), **{name: counts[name] for name in ("upper", "lower", "other")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "phrases", "massive-dir", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    data = args.root / "data"
    stats = json.loads((data / "stats.json").read_text())["languages"]
    labels = [lang for lang in LOCALES for _ in range(stats[lang]["train_lines"])]
    random.Random(0).shuffle(labels)
    train_path = data / "train.txt"
    lines = train_path.read_text(encoding="utf8")[1:-1].split("\n")
    if len(lines) != len(labels):
        raise ValueError("The line count differs from the recorded preparation order")
    english = [line for line, lang in zip(lines, labels) if lang == "en"]
    paths = {"flores_devtest": data / "flores/devtest/en.txt", "york": args.phrases,
             "massive_test_500": args.massive_dir / "en.txt"}
    record = {"definition": "Unicode case of each English sentence's initial code point, preserving source text.",
              "cc100_train": audit(english),
              "input_sha256": {"train": hashlib.sha256(train_path.read_bytes()).hexdigest()}}
    for domain, path in paths.items():
        record[domain] = audit(path.read_text(encoding="utf8").splitlines())
        record["input_sha256"][domain] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
