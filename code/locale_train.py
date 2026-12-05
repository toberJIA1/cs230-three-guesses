"""Run the fixed-budget keyboard-locale ablation paired with untagged Transformers.

Prepare/audit once: python locale_train.py --root baseline --out . --prepare
Train one seed: python locale_train.py --root baseline --out . --seed 17 --device cuda
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import random
import time

import torch
import torch.nn.functional as F

import fullbudget_train as control
from locale_model import LOCALES, LocaleTransformer, make_locale_model


INPUTS = {**control.INPUT_HASHES,
          "data/stats.json": "041de3562120225afb649aec0f06eccd61297b0677b8135390d5a7953c2df909"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def model_hash(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return hashlib.sha256(buf.getbuffer()).hexdigest()


def prepare(root):
    for name, expected in INPUTS.items():
        if digest(root / name) != expected:
            raise ValueError(f"Input hash mismatch: {name}")
    vocab = json.loads((root / "data/vocab.json").read_text(encoding="utf8"))
    index = {c: i for i, c in enumerate(vocab)}
    stats = json.loads((root / "data/stats.json").read_text(encoding="utf8"))["languages"]
    if tuple(stats) != LOCALES:
        raise ValueError("Language blocks differ from prepare_data.LANGS order")
    text = (root / "data/train.txt").read_text(encoding="utf8")
    if not text.startswith("\n") or not text.endswith("\n"):
        raise ValueError("Training file misses a boundary separator")
    lines = text[1:-1].split("\n")
    labels = [i for i, lang in enumerate(LOCALES) for _ in range(stats[lang]["train_lines"])]
    if len(labels) != len(lines):
        raise ValueError("Training line count differs from the source blocks")
    random.Random(0).shuffle(labels)
    tag_bytes = bytearray()
    chars, counts = Counter(), Counter()
    for tag, line in zip(labels, lines):
        if not line:
            raise ValueError("Unexpected empty line")
        chars[tag] += len(line)
        counts[tag] += 1
        # BOS (first or internal newline) belongs to the upcoming line.
        tag_bytes.extend(bytes([tag]) * (len(line) + 1))
    tag_bytes.append(0)  # terminal separator has no following line and is outside all sampled windows
    if len(tag_bytes) != len(text):
        raise ValueError("Character/locale sequence length mismatch")
    audit = {}
    for i, lang in enumerate(LOCALES):
        if (counts[i], chars[i]) != (stats[lang]["train_lines"], stats[lang]["train_chars"]):
            raise ValueError(f"Per-locale source reconstruction failed for {lang}")
        audit[lang] = dict(lines=counts[i], characters=chars[i])
    tag_hash = hashlib.sha256(tag_bytes).hexdigest()
    corpus = torch.tensor([index.get(c, 1) for c in text], dtype=torch.long)
    tags = torch.frombuffer(tag_bytes, dtype=torch.uint8)
    return corpus, tags, len(vocab), dict(per_language=audit, locale_bytes_sha256=tag_hash,
                                          corpus_codepoints=len(text), lines=len(lines))


def verify_zero_tag(root, n_vocab):
    """Check the extra row lookup consumes no randomness and preserves tied-backbone gradients."""
    from sys import path
    path.insert(0, str(root.resolve()))
    from train_char_model import CharTransformer
    torch.manual_seed(17)
    base = CharTransformer(n_vocab, 256, 4, 4, 512, 0.1)
    rng = torch.get_rng_state()
    tagged = LocaleTransformer(base).train()
    if not torch.equal(rng, torch.get_rng_state()):
        raise ValueError("Adding the locale embedding consumed RNG draws")
    tokens = torch.tensor([[0, 2, 5, 13], [0, 3, 11, 3]])
    target = torch.tensor([[2, 5, 13, 17], [3, 11, 3, 15]]).flatten()
    locale = torch.tensor([[0], [4]])
    logits = base(tokens)
    F.cross_entropy(logits.reshape(-1, n_vocab), target).backward()
    grads = {k: v.grad.clone() for k, v in base.named_parameters()}
    base.zero_grad(set_to_none=True)
    torch.set_rng_state(rng)
    observed = tagged(tokens, locale)
    if not torch.equal(observed, logits):
        raise ValueError("Zero-tag forward mismatch")
    F.cross_entropy(observed.reshape(-1, n_vocab), target).backward()
    if any(not torch.equal(grads[name], v.grad) for name, v in base.named_parameters()):
        raise ValueError("Zero-tag backbone gradient mismatch")
    nonzero = torch.where(tagged.locale.weight.grad.abs().sum(dim=-1) > 0)[0].tolist()
    if nonzero != [0, 4]:
        raise ValueError("Locale-gradient support differs from the supplied locale IDs")
    return dict(backend="CPU float32, dropout enabled with matched RNG state", samples=2, positions=8,
                forward_equal=True, all_backbone_gradients_equal=True,
                initialization_rng_equal=True, nonzero_gradient_locale_ids=nonzero)


def protocol(audit):
    folder = Path(__file__).resolve().parent
    return dict(
        seeds=list(control.SEEDS), paired_control="native CUDA untagged at same seed",
        change="Add one zero-initialized learnable 10x256 locale embedding at each input position.",
        metadata="Supplied keyboard locale; no inference from the target or devtest labels.",
        backbone="Unmodified 4-layer, 4-head, width 256, learned 512-position Transformer with tied embedding/head and 0.1 dropout",
        locale_order=list(LOCALES), trainable_parameters=4510976, added_parameters=2560,
        budget=dict(updates=control.STEPS, batch=control.BATCH, context=control.CONTEXT,
                    targets_per_seed=control.STEPS * control.TARGETS),
        training="Same CPU-seeded initial backbone, ordered CPU randint windows, CUDA dropout seed, FP32, AdamW(.9,.95), weight decay .1, gradient clip 1 and step-indexed warmup/cosine as fullbudget_train.py. No AMP or TF32.",
        data="Follow pinned CC-100 preparation. Repeat each locale for its original line count in preparation order; apply Python random.Random(0).shuffle, verifying ten line and character counts. Each leading/interior newline takes the following line's locale; the unused terminal position has sentinel 0.",
        input_sha256=INPUTS, train_data_audit=audit,
        code_sha256={name: digest(folder / name) for name in ["fullbudget_train.py", "locale_model.py", "locale_train.py"]},
        preparation_code_sha256="64e6066600c175b3a11e5a10768babaaad39d606409d35e91b7f85be4c474090",
        checkpoint="Final fixed optimizer update only. Restart includes both RNGs and AdamW state.",
        endpoint="Previously scored FLORES devtest and 500 English typing phrases are follow-up tests. Retain all paired seeds independently of test outcomes.")


def train(args, data, plan):
    corpus, tags, n_vocab, _ = data
    seed, device = args.seed, torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Tagged protocol requires the paired CUDA training environment")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(len(corpus) - control.CONTEXT - 1, (control.STEPS, control.BATCH), generator=g)
    columns = torch.arange(control.CONTEXT + 1)
    torch.manual_seed(seed)
    model = make_locale_model(args.root, n_vocab)
    init_backbone, init_tagged = model_hash(model.base), model_hash(model)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, betas=(.9, .95), weight_decay=.1, foreach=False)
    torch.cuda.manual_seed(seed)
    r = args.out / "results"
    w = args.out / "checkpoints/locale"
    record, restart, final = r / f"locale_training_{seed}.json", w / f"seed_{seed}.restart.pt", w / f"seed_{seed}.pt"
    run = dict(seed=seed, device=str(device), hardware=control.hardware(device), torch=str(torch.__version__),
               python=platform.python_version(), dtype="float32", initial_weight_sha256=init_tagged,
               initial_backbone_sha256=init_backbone, trainable_parameters=sum(p.numel() for p in model.parameters()),
               protocol_sha256=digest(r / "locale_training_protocol.json"), complete=False,
               steps=0, sampled_targets=0, elapsed_seconds=0., measurements=[])
    if run["trainable_parameters"] != plan["trainable_parameters"]:
        raise ValueError("Unexpected parameter count")
    if record.exists() and json.loads(record.read_text())["complete"]:
        previous = json.loads(record.read_text())
        if previous["protocol_sha256"] != run["protocol_sha256"] or digest(final) != previous["checkpoint_sha256"]:
            raise ValueError("Completed checkpoint / registered protocol mismatch")
        print(f"Verified completed locale seed {seed}", flush=True)
        return
    if restart.exists():
        state = torch.load(restart, map_location="cpu", weights_only=True)
        saved = state["log"]
        for k in ("seed", "device", "hardware", "torch", "initial_weight_sha256", "protocol_sha256"):
            if saved[k] != run[k]:
                raise ValueError(f"Restart mismatch: {k}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["device_rng"])
        run = saved
        del state
    control.atomic_save(record, run)
    prev = run["elapsed_seconds"]
    begin = time.monotonic()
    print(f"Starting locale seed={seed}, update={run['steps']+1}, device={run['hardware']['gpu']}", flush=True)
    for step in range(run["steps"]+1, args.stop_after+1):
        loc = starts[step - 1, :, None] + columns
        batch = corpus[loc].to(device)
        locales = tags[loc[:, :-1]].to(device, dtype=torch.long)
        lr = .001 * min(1., step/200) * (.1 + .45 * (1 + math.cos(math.pi*(step-1)/(control.STEPS-1))))
        for group in opt.param_groups:
            group["lr"] = lr
        logits = model(batch[:, :-1], locales)
        loss = F.cross_entropy(logits.reshape(-1, n_vocab), batch[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % control.LOG_EVERY == 0 or step == args.stop_after:
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite loss at update {step}")
            elapsed = prev + time.monotonic() - begin
            run.update(steps=step, sampled_targets=control.TARGETS*step, elapsed_seconds=elapsed)
            run["measurements"].append(dict(step=step, sampled_targets=step*control.TARGETS, train_ce=value,
                                            lr=lr, elapsed_seconds=elapsed))
            if step % control.SAVE_EVERY == 0 or step == args.stop_after:
                control.atomic_save(restart, dict(model=model.state_dict(), optimizer=opt.state_dict(),
                    cpu_rng=torch.get_rng_state(), device_rng=torch.cuda.get_rng_state(), log=run), tensor=True)
            control.atomic_save(record, run)
            print(f"locale seed={seed} step={step}/{control.STEPS} CE={value:.5f} elapsed={elapsed:.1f}s", flush=True)
        del logits, loss, batch, locales
    if run["steps"] == control.STEPS:
        control.atomic_save(final, model.to("cpu").state_dict(), tensor=True)
        run.update(complete=True, checkpoint_sha256=digest(final),
                   locale_row_l2_norms=model.locale.weight.detach().norm(dim=-1).tolist())
        control.atomic_save(record, run)
        print(f"Complete locale seed {seed}: {run['checkpoint_sha256']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=["cuda"], default="cuda")
    ap.add_argument("--seed", type=int, choices=control.SEEDS)
    ap.add_argument("--stop-after", type=int, default=control.STEPS)
    ap.add_argument("--prepare", action="store_true", help="Create and audit frozen protocol on CPU")
    args = ap.parse_args()
    if not args.prepare and args.seed is None:
        ap.error("--seed is required to train")
    if not 1 <= args.stop_after <= control.STEPS:
        ap.error("Invalid --stop-after")
    torch.set_num_threads(2)
    data = prepare(args.root)
    registered = protocol(data[3])
    folder = args.out / "results"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "locale_training_protocol.json"
    if args.prepare:
        if path.exists() and json.loads(path.read_text()) != registered:
            raise ValueError("Existing locale protocol differs")
        proof = verify_zero_tag(args.root, data[2])
        control.atomic_save(path, registered)
        control.atomic_save(folder / "locale_zero_tag_audit.json", proof)
        print(json.dumps(proof), flush=True)
        return
    if not path.exists() or json.loads(path.read_text()) != registered:
        raise ValueError("Registered study protocol missing or changed: run --prepare first")
    weights = args.out / "checkpoints/locale"
    weights.mkdir(parents=True, exist_ok=True)
    with (weights / f"seed_{args.seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args, data, registered)


if __name__ == "__main__":
    main()
