"""Evaluate the registered checkpoints and paired FLORES development contrasts."""
import argparse
import json
from pathlib import Path

import torch

from fullbudget_train import atomic_save
from hybrid import Lexicon, counts, mix, read_split, run_batches
from locale_eval import matched_checkpoints, tagged_probs
from locale_model import LOCALE_IDS
from locale_train import digest


@torch.inference_mode()
def evaluate(root, out, step, plan):
    directory = out / "checkpoints/budget_extension"
    vocab = json.loads((root / "data/vocab.json").read_text())
    index = {c: i for i, c in enumerate(vocab)}
    models = matched_checkpoints(out, root, plan["seed"], len(vocab))
    untagged, tagged, parents = models
    checksums = {}
    for name, model in (("untagged", untagged), ("tagged", tagged)):
        parent = parents[name + "_checkpoint_sha256"]
        if parent != plan[name + "_parent_sha256"]:
            raise ValueError("Parent differs from protocol")
        checksums[name] = parent
        if step:
            path = directory / f"{name}_{step}.pt"
            meta = json.loads(path.with_suffix(".json").read_text())
            if (meta["extra_steps"] != step or meta["arm"] != name or
                    meta["sampled_targets"] != (step + plan["parent_steps"]) * 32768 or
                    meta["protocol_sha256"] != digest(out / "results/budget_extension_protocol.json") or
                    meta["checkpoint_sha256"] != digest(path)):
                raise ValueError(f"Snapshot mismatch: {path}")
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            checksums[name] = meta["checkpoint_sha256"]
    for line in (out / "baseline/data.sha256").read_text().splitlines():
        expected, filename = line.split()
        if "/dev/" in filename or filename.endswith(("train.txt", "vocab.json")):
            if digest(root / Path(filename).relative_to("baseline")) != expected:
                raise ValueError(f"Corpus checksum mismatch: {filename}")
    lex = Lexicon((root / "data/train.txt").read_text(), vocab)
    datasets = read_split(root, "dev")
    ids = [i for i in range(len(datasets["en"])) if i % 5 in (3, 4)]
    if len(ids) != 398 or set(datasets) != set(LOCALE_IDS):
        raise ValueError("Unexpected development dataset")
    rows = {}
    for lang, texts in datasets.items():
        if len(texts) != len(datasets["en"]):
            raise ValueError("Unaligned FLORES sentences")
        by_id = {}
        for group, lengths, y, ng, base, _ in run_batches(texts, ids, lex, untagged, index, "cpu", 8):
            conditioned = tagged_probs(tagged, texts, group, lengths, index, LOCALE_IDS[lang])
            hits = [counts(mix(ng, probs, .75), y) for probs in (base, conditioned)]
            per_text = torch.cat(hits, dim=1).split(lengths)
            for sid, length, hits_for_text in zip(group, lengths, per_text):
                by_id[sid] = [length, *hits_for_text.long().sum(0).tolist()]
        rows[lang] = [by_id[i] for i in ids]
        print(f"{step}: {lang} scored", flush=True)
    atomic_save(out / f"results/budget_extension_dev_{step}.json", dict(
        step=step, checkpoint_sha256=checksums, ids=ids, columns=[
            "positions", "untagged_hits1", "untagged_hits3", "tagged_hits1", "tagged_hits3"], rows=rows))


def summarize(out, plan):
    rates, bootstrap, points = {}, {}, {}
    ids, positions = None, None
    for step in plan["snapshots"]:
        run = json.loads((out / f"results/budget_extension_dev_{step}.json").read_text())
        if ids is None:
            ids = run["ids"]
            sampled = torch.randint(len(ids), (2000, len(ids)), generator=torch.Generator().manual_seed(230))
            freq = torch.zeros(sampled.shape, dtype=torch.float64).scatter_add_(
                1, sampled, torch.ones_like(sampled, dtype=torch.float64))
        if run["ids"] != ids:
            raise ValueError("Misaligned text IDs")
        rows = torch.tensor([run["rows"][lang] for lang in sorted(LOCALE_IDS)], dtype=torch.float64)
        n = rows[:, :, 0]
        if positions is not None and not torch.equal(n, positions):
            raise ValueError("Misaligned target counts")
        positions = n
        for arm, h1, h3 in (("untagged", 1, 2), ("tagged", 3, 4)):
            hits = rows[:, :, h3]
            name = f"{arm}_{step}"
            rates[name] = (hits.sum(1) / n.sum(1)).mean().item() * 100
            bootstrap[name] = ((freq @ hits.T) / (freq @ n.T)).mean(1) * 100
            points[name] = dict(top3_percent=rates[name], top1_percent=(
                (rows[:, :, h1].sum(1) / n.sum(1)).mean().item()*100))
    contrasts = {}
    for left, right in (("untagged_8655", "untagged_0"), ("tagged_8655", "tagged_0"),
                        ("untagged_8655", "tagged_0"), ("tagged_8655", "untagged_8655")):
        delta = bootstrap[left] - bootstrap[right]
        contrasts[f"{left}_minus_{right}"] = dict(percentage_points=rates[left] - rates[right],
            paired_text_ci95=torch.quantile(delta, torch.tensor([.025, .975], dtype=delta.dtype)).tolist())
    atomic_save(out / "results/budget_extension_summary.json", dict(
        protocol_sha256=digest(out / "results/budget_extension_protocol.json"),
        aligned_development_ids=len(ids), languages=len(LOCALE_IDS), character_positions=int(positions.sum()),
        points=points, contrasts=contrasts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--step", choices=["0", "4328", "8655", "summarize"], required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    plan = json.loads((args.out / "results/budget_extension_protocol.json").read_text())
    if args.step == "summarize":
        summarize(args.out, plan)
    else:
        evaluate(args.root, args.out, int(args.step), plan)


if __name__ == "__main__":
    main()
