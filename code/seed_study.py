"""Fixed-budget, independent Transformer training and frozen-policy replication.

Run the train, evaluate and summarize phases in order. --root takes the
baseline directory with the prepared CC-100/FLORES data and train_char_model.py.
All decisions are recorded before model initialization. --out takes a project
directory with results/hybrid_frozen.json. Completed seeds can be resumed.
"""

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import torch
import torch.nn.functional as F

from hybrid import Lexicon, evaluate, read_split, summaries, write_json

SEEDS = (17, 29, 43)
STEPS = 3072
BATCH = 16
CONTEXT = 512
WARMUP = 200
PAIRS = (
    ("fixed", "ngram"),
    ("cascade", "ngram"),
    ("fixed", "transformer"),
    ("cascade", "transformer"),
    ("cascade", "fixed"),
)
BOOTSTRAP_SEED = 20261202


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def confirm(path, obj):
    if path.exists():
        if load(path) != obj:
            raise ValueError(
                f"Protocol or inputs changed at {path}; use a fresh project output directory."
            )
    else:
        write_json(path, obj)


def make_model(root, width):
    sys.path.insert(0, str(root.resolve()))
    from train_char_model import CharTransformer

    return CharTransformer(width, d=256, layers=4, heads=4, block=CONTEXT, dropout=0.1)


def protocol(root, out):
    return dict(
        seeds=list(SEEDS),
        init="Independent N(0, 0.02^2) initialization; no checkpoint input",
        architecture=dict(layers=4, width=256, heads=4, context=CONTEXT, dropout=0.1),
        steps=STEPS,
        batch=BATCH,
        targets_per_seed=STEPS * BATCH * CONTEXT,
        training="Cross entropy; AdamW betas (0.9,0.95), weight decay 0.1, global grad clip 1.0",
        schedule="Peak 0.001, 200-step linear warmup multiplied by a cosine decay reaching 0.0001 at final step",
        sampling="Uniform random CC-100 character windows. Each seed controls initialization, dropout and its independent sampling stream.",
        checkpoint="Final fixed step only; no validation-based early stopping or model selection",
        evaluation="Follow-up analysis of the already-reported FLORES-200 devtest split; original gate and fixed alpha transfer unchanged",
        train_sha256=sha(root / "data/train.txt"),
        vocab_sha256=sha(root / "data/vocab.json"),
        frozen_gate_sha256=sha(out / "results/hybrid_frozen.json"),
        model_code_sha256=sha(root / "train_char_model.py"),
        bootstrap=dict(
            replicates=2000,
            seed=BOOTSTRAP_SEED,
            paired_unit="aligned sentence ID across ten translations",
        ),
    )


def train_one(root, out, n_vocab, corpus, device, seed):
    checkpoint = out / f"checkpoints/seed_study/seed_{seed}.pt"
    record = out / f"results/seed_study_training_{seed}.json"
    if record.exists() and load(record).get("complete"):
        if sha(checkpoint) != load(record)["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch for seed {seed}")
        print(f"Skipping verified completed seed {seed}", flush=True)
        return
    torch.manual_seed(seed)
    model = make_model(root, n_vocab)
    init = io.BytesIO()
    torch.save(model.state_dict(), init)
    init_hash = hashlib.sha256(init.getbuffer()).hexdigest()
    del init
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, betas=(0.9, 0.95), weight_decay=0.1)
    torch.manual_seed(seed)
    if device.type == "mps":
        torch.mps.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    starts = torch.randint(len(corpus) - CONTEXT, (STEPS, BATCH), generator=generator)
    columns = torch.arange(CONTEXT + 1)
    log = dict(
        seed=seed,
        device=str(device),
        python=platform.python_version(),
        torch=str(torch.__version__),
        dtype="float32",
        targets_per_update=BATCH * CONTEXT,
        trainable_parameters=sum(p.numel() for p in model.parameters()),
        initial_weight_sha256=init_hash,
        complete=False,
        measurements=[],
    )
    clock = time.perf_counter()
    for i, offsets in enumerate(starts):
        batch = corpus[offsets[:, None] + columns].to(device)
        step = i + 1
        progress = i / (STEPS - 1)
        lr = 0.001 * min(1.0, step / WARMUP) * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, n_vocab), batch[:, 1:].reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 128 == 0:
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite loss on step {step}")
            elapsed = time.perf_counter() - clock
            log["measurements"].append(
                dict(
                    step=step,
                    sampled_targets=step * BATCH * CONTEXT,
                    train_ce=value,
                    lr=lr,
                    elapsed_seconds=elapsed,
                )
            )
            write_json(record, log)
            print(
                f"seed {seed} step {step}/{STEPS} loss {value:.4f} elapsed {elapsed:.1f}s",
                flush=True,
            )
    staging = checkpoint.with_suffix(".tmp")
    torch.save(model.to("cpu").state_dict(), staging)
    os.replace(staging, checkpoint)
    log.update(
        complete=True,
        sampled_targets=STEPS * BATCH * CONTEXT,
        steps=STEPS,
        elapsed_seconds=time.perf_counter() - clock,
        checkpoint_sha256=sha(checkpoint),
    )
    write_json(record, log)


def score_one(root, out, lexicon, devtest, vocab_index, frozen, seed, device):
    weights = out / f"checkpoints/seed_study/seed_{seed}.pt"
    metadata = load(out / f"results/seed_study_training_{seed}.json")
    assert metadata["complete"] and metadata["checkpoint_sha256"] == sha(weights)
    model = make_model(root, len(vocab_index))
    model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    model.to(device).eval()
    tables = evaluate(devtest, lexicon, model, vocab_index, device, 8, frozen["gate"], frozen)
    write_json(
        out / f"results/seed_study_devtest_{seed}.json", dict(seed=seed, methods=summaries(tables))
    )
    rows = {
        method: {lang: [d[i] for i in sorted(d)] for lang, d in langs.items()}
        for method, langs in tables.items()
    }
    write_json(out / f"results/seed_study_sentences_{seed}.json", rows)


def summarize(out):
    # Bootstrap the same aligned sentence IDs for every language, system and seed.
    rng = torch.Generator().manual_seed(BOOTSTRAP_SEED)
    last_n = None
    all_rows = {}
    seed_logs = []
    for seed in SEEDS:
        data = load(out / f"results/seed_study_sentences_{seed}.json")
        langs = sorted(data["ngram"])
        rows = {
            m: torch.tensor([ls[k] for k in langs], dtype=torch.float64) for m, ls in data.items()
        }
        n = rows["ngram"][:, :, 0]
        assert list(n.shape) == [10, 1012] and int(n.sum()) == 1156149
        if last_n is not None:
            assert torch.equal(n, last_n) and torch.equal(
                rows["ngram"], all_rows[SEEDS[0]]["ngram"]
            )
        assert all(torch.equal(v[:, :, 0], n) for v in rows.values())
        last_n = n
        all_rows[seed] = rows
        seed_logs.append(load(out / f"results/seed_study_training_{seed}.json"))
    assert len({l["initial_weight_sha256"] for l in seed_logs}) == len(SEEDS)
    assert len({l["checkpoint_sha256"] for l in seed_logs}) == len(SEEDS)
    sample = torch.randint(n.shape[1], (2000, n.shape[1]), generator=rng)
    freq = torch.zeros((2000, n.shape[1]), dtype=torch.float64)
    freq.scatter_add_(1, sample, torch.ones_like(sample, dtype=torch.float64))
    denom = freq @ n.T
    per_seed = {}
    for seed, rows in all_rows.items():
        metrics = load(out / f"results/seed_study_devtest_{seed}.json")["methods"]
        deltas = {}
        for a, b in PAIRS:
            delta = rows[a][:, :, 2] - rows[b][:, :, 2]
            draws = (1000 * (freq @ delta.T) / denom).mean(dim=1)
            effect = float((1000 * delta.sum(dim=1) / n.sum(dim=1)).mean())
            ci = torch.quantile(draws, torch.tensor([0.025, 0.975], dtype=draws.dtype)).tolist()
            deltas[a + "_vs_" + b] = dict(fewer_misses_per_1000=effect, paired_sentence_ci95=ci)
        per_seed[str(seed)] = dict(
            methods={
                m: {k: v for k, v in val.items() if k.startswith("macro_")}
                for m, val in metrics.items()
            },
            effects=deltas,
        )
    methods = {}
    for m in all_rows[SEEDS[0]]:
        vals = torch.tensor(
            [v["methods"][m]["macro_top3_error"] for v in per_seed.values()], dtype=torch.float64
        )
        methods[m] = dict(
            mean=float(vals.mean()),
            sd_between_seeds=float(vals.std()),
            min=float(vals.min()),
            max=float(vals.max()),
        )
    summary = dict(
        split="FLORES-200 devtest, follow-up on the existing benchmark",
        languages=langs,
        positions=int(n.sum()),
        per_seed=per_seed,
        macro_top3_error_across_three_seeds=methods,
        note="Paired intervals condition on each model and quantify sentence sampling only. SD is descriptive variability across three runs.",
    )
    write_json(out / "results/seed_study_summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("train", "evaluate", "summarize"))
    ap.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory with baseline code and prepared training data",
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Project directory containing results/hybrid_frozen.json",
    )
    ap.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    ap.add_argument(
        "--seed", type=int, choices=SEEDS, help="Run a single seed; default is all predefined seeds"
    )
    args = ap.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    (out / "results").mkdir(exist_ok=True, parents=True)
    (out / "checkpoints/seed_study").mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    if args.phase == "summarize":
        summarize(out)
        return
    confirm(out / "results/seed_study_protocol.json", protocol(root, out))
    vocab = load(root / "data/vocab.json")
    index = {c: i for i, c in enumerate(vocab)}
    device = torch.device(args.device)
    seeds = (args.seed,) if args.seed is not None else SEEDS
    train_text = (root / "data/train.txt").read_text(encoding="utf8")
    if args.phase == "train":
        corpus = torch.tensor([index.get(c, 1) for c in train_text])
        for seed in seeds:
            train_one(root, out, len(vocab), corpus, device, seed)
    else:
        lexicon = Lexicon(train_text, vocab)
        frozen = load(out / "results/hybrid_frozen.json")
        test = read_split(root, "devtest")
        for seed in seeds:
            score_one(root, out, lexicon, test, index, frozen, seed, device)


if __name__ == "__main__":
    main()
