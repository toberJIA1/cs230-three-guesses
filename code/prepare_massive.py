"""Prepare an ID-selected, ten-language assistant-command test set from MASSIVE 1.0."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile


SOURCE_URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz"
SOURCE_SHA256 = "7df623fd2d300a4d235d6ee5bd396c9a28258d3a0ccb29abdb054506eba153f8"
PREFIX = "cs230-locale-massive-v1:"
LOCALES = {"en": "en-US", "de": "de-DE", "fr": "fr-FR", "es": "es-ES", "ru": "ru-RU",
           "ar": "ar-SA", "hi": "hi-IN", "zh-Hans": "zh-CN", "ja": "ja-JP", "ko": "ko-KR"}


def test_partition(archive, locale):
    selected = {}
    with archive.extractfile(f"1.0/data/{locale}.jsonl") as stream:
        for line in stream:
            row = json.loads(line)
            if row["partition"] != "test":
                continue
            uid = int(row["id"])
            if str(uid) != row["id"] or row["locale"] != locale or uid in selected:
                raise ValueError(f"Invalid or repeated test ID in {locale}")
            selected[uid] = row["utt"]
    return selected


def selection_hash(uid):
    return hashlib.sha256((PREFIX + str(uid)).encode("utf8")).digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "out", "manifest", "root"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("MASSIVE 1.0 source SHA-256 mismatch")
    sys.path.insert(0, str(args.root.resolve()))
    from prepare_data import clean
    with tarfile.open(args.archive, "r:gz") as archive:
        data = {lang: test_partition(archive, loc) for lang, loc in LOCALES.items()}
    shared = set.intersection(*(set(rows) for rows in data.values()))
    ids = sorted(sorted(shared, key=lambda uid: (selection_hash(uid), uid))[:500])
    if len(ids) != 500:
        raise ValueError("Fewer than 500 aligned TEST IDs")
    args.out.mkdir(parents=True, exist_ok=True)
    train_lines = set((args.root / "data/train.txt").read_text(encoding="utf8").split("\n"))
    vocabulary = set(json.loads((args.root / "data/vocab.json").read_text(encoding="utf8"))[2:])
    file_hashes, audits, any_overlap = {}, {}, set()
    for lang, rows in data.items():
        texts = [clean(rows[uid]) for uid in ids]
        if any(not t or t.splitlines() != [t] for t in texts):
            raise ValueError(f"Empty or multiline command in selected {lang} sample")
        encoded = ("\n".join(texts) + "\n").encode("utf8")
        (args.out / f"{lang}.txt").write_bytes(encoded)
        file_hashes[lang] = hashlib.sha256(encoded).hexdigest()
        overlapping = [i for i, t in zip(ids, texts) if t in train_lines]
        any_overlap.update(overlapping)
        audits[lang] = {"partition_count": len(rows), "selected_count": len(texts),
                        "unique_cleaned_texts": len(set(texts)), "positions": sum(map(len, texts)),
                        "oov_positions": sum(c not in vocabulary for t in texts for c in t),
                        "max_length": max(map(len, texts)), "exact_training_match_ids": overlapping}
    manifest = {"dataset": "Amazon MASSIVE 1.0", "source_url": SOURCE_URL,
                "source_sha256": SOURCE_SHA256, "license": "CC BY 4.0",
                "attribution": "Copyright Amazon.com, Inc. or its affiliates. Underlying English text adapted from SLURP.",
                "split": "test", "field": "utt", "locales": LOCALES,
                "selection": "500 lowest SHA-256 digests of the prefix plus the UTF-8 decimal ID, among common test IDs; emitted in numerical ID order.",
                "hash_prefix": PREFIX, "normalization": "Milestone prepare_data.clean; preserve case and punctuation.",
                "common_test_ids": len(shared), "selected_ids": ids, "file_sha256": file_hashes,
                "per_language_audit": audits, "aligned_ids_with_any_exact_training_overlap": sorted(any_overlap),
                "clean_aligned_ids": len(ids) - len(any_overlap)}
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(f"{len(ids)} aligned IDs, {sum(a['positions'] for a in audits.values()):,} positions, "
          f"{len(any_overlap)} aligned IDs contain an exact training-line match.")


if __name__ == "__main__":
    main()
