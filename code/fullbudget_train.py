"""Train one matched-budget Transformer replica on MPS or CUDA.

Example: python fullbudget_train.py --root baseline --out . --device cuda --seed 29
The baseline directory supplies train_char_model.py, data/train.txt and data/vocab.json.
Use --stop-after 1 for a real one-update smoke run, then omit it to resume.
"""
import argparse
import fcntl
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


SEEDS = (17, 29, 43)
STEPS, BATCH, CONTEXT = 8655, 64, 512
TARGETS = BATCH * CONTEXT
LOG_EVERY, SAVE_EVERY = 64, 256
INPUT_HASHES = {
    "train_char_model.py": "10e6d247d8780c447bb093eeb367b2f9e7d2e8f40ef41b93070d113521ed3d1d",
    "data/train.txt": "242ea33ed703fdc0513ff5395a638f1cc1768da175711b4bf83b5ea22332c943",
    "data/vocab.json": "7db9eb4312746491b78e7159ae5bf24e2621177b420d3f3b64489dd8502c8bb6",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_save(path, value, tensor=False):
    tmp = path.with_name(path.name + ".tmp")
    if tensor:
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, path)


def device_rng(device, value=None):
    backend = torch.mps if device.type == "mps" else torch.cuda
    if value is None:
        return backend.get_rng_state()
    backend.set_rng_state(value)


def hardware(device):
    if device.type == "cuda":
        gpu = torch.cuda.get_device_properties(device)
        return dict(gpu=gpu.name, cuda=torch.version.cuda, vram_bytes=gpu.total_memory)
    from subprocess import check_output
    chip = check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return dict(gpu=chip, macos=platform.mac_ver()[0])


def run(args, results, weights):
    device = torch.device(args.device)
    available = torch.backends.mps.is_available() if device.type == "mps" else torch.cuda.is_available()
    if not available:
        raise RuntimeError(f"Requested training device unavailable: {device}")
    for name, expected in INPUT_HASHES.items():
        if digest(args.root / name) != expected:
            raise ValueError(f"Input checksum mismatch: {name}")
    seed = args.seed
    final = weights / f"seed_{seed}.pt"
    restart = weights / f"seed_{seed}.restart.pt"
    record = results / f"fullbudget_training_{seed}.json"
    settings = dict(
        seed=seed, input_sha256=INPUT_HASHES, steps=STEPS, batch=BATCH, context=CONTEXT,
        sampled_targets=STEPS * TARGETS, layers=4, width=256, heads=4, dropout=0.1,
        optimizer="AdamW", adam_betas=[0.9, 0.95], weight_decay=0.1, gradient_clip=1.0,
        loss="cross entropy over all next-character targets", warmup_steps=200, peak_lr=0.001,
        schedule="min(step/200,1) times step-indexed cosine 0.001 to 0.0001 over 8655 updates",
        precision="float32, no autocast, CUDA TF32 disabled",
        sampling="independent seeded CPU torch.Generator; all [8655,64] starts from randint(0,N-512-1)",
        evaluation="final fixed step; already-used FLORES devtest and 500 English typing phrases",
        script_sha256=digest(Path(__file__)),
    )
    plan = results / f"fullbudget_protocol_{seed}.json"
    if plan.exists() and json.loads(plan.read_text()) != settings:
        raise ValueError("Training protocol differs from the existing run")
    if not plan.exists():
        atomic_save(plan, settings)
    if record.exists():
        previous = json.loads(record.read_text())
        if previous["complete"]:
            if digest(final) != previous["checkpoint_sha256"]:
                raise ValueError("Completed weight checksum mismatch")
            print(f"Seed {seed} already complete and verified", flush=True)
            return

    sys.path.insert(0, str(args.root.resolve()))
    from train_char_model import CharTransformer
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    vocab = json.loads((args.root / "data/vocab.json").read_text())
    index = {c: i for i, c in enumerate(vocab)}
    text = (args.root / "data/train.txt").read_text(encoding="utf8")
    corpus = torch.tensor([index.get(c, 1) for c in text], dtype=torch.long)
    del text
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(len(corpus) - CONTEXT - 1, (STEPS, BATCH), generator=g)
    columns = torch.arange(CONTEXT + 1)
    torch.manual_seed(seed)
    model = CharTransformer(len(vocab), 256, 4, 4, CONTEXT, 0.1)
    initial = io.BytesIO()
    torch.save(model.state_dict(), initial)
    init_hash = hashlib.sha256(initial.getbuffer()).hexdigest()
    del initial
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, betas=(0.9, 0.95),
                                  weight_decay=0.1, foreach=False)
    if device.type == "mps":
        torch.mps.manual_seed(seed)
    else:
        torch.cuda.manual_seed(seed)

    spec = hardware(device)
    log = dict(seed=seed, complete=False, device=str(device), hardware=spec,
               torch=str(torch.__version__), python=platform.python_version(), dtype="float32",
               initial_weight_sha256=init_hash, trainable_parameters=sum(p.numel() for p in model.parameters()),
               steps=0, sampled_targets=0, elapsed_seconds=0., measurements=[])
    if restart.exists():
        state = torch.load(restart, weights_only=True, map_location="cpu")
        if state["settings"] != settings:
            raise ValueError("Restart checkpoint protocol mismatch")
        saved = state["log"]
        for k in ("seed", "hardware", "device", "torch", "initial_weight_sha256"):
            if saved[k] != log[k]:
                raise ValueError(f"Restart checkpoint environment differs in {k}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        device_rng(device, state["device_rng"])
        log = saved
        del state
        print(f"Resuming seed {seed} after update {log['steps']}", flush=True)
    elif record.exists():
        print("Restarting from the original seed because no restart checkpoint was committed", flush=True)
    atomic_save(record, log)
    first, elapsed = log["steps"] + 1, log["elapsed_seconds"]
    begin = time.monotonic()
    print(f"Starting {device} {spec['gpu']} seed {seed}, step {first}, budget {STEPS} updates", flush=True)
    for step in range(first, args.stop_after + 1):
        batch = corpus[starts[step - 1, :, None] + columns].to(device)
        lr = .001 * min(1., step / 200) * (.1 + .45 * (1 + math.cos(math.pi * (step - 1) / (STEPS - 1))))
        for group in optimizer.param_groups:
            group["lr"] = lr
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, len(vocab)), batch[:, 1:].reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % LOG_EVERY == 0 or step == args.stop_after:
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError(f"Non-finite loss on update {step}")
            seconds = elapsed + time.monotonic() - begin
            log.update(steps=step, sampled_targets=step * TARGETS, elapsed_seconds=seconds)
            log["measurements"].append(dict(step=step, sampled_targets=step * TARGETS, train_ce=value,
                                            lr=lr, elapsed_seconds=seconds))
            if step % SAVE_EVERY == 0 or step == args.stop_after:
                atomic_save(restart, dict(settings=settings, model=model.state_dict(),
                                          optimizer=optimizer.state_dict(), cpu_rng=torch.get_rng_state(),
                                          device_rng=device_rng(device), log=log), tensor=True)
            atomic_save(record, log)
            print(f"seed={seed} step={step}/{STEPS} targets={step * TARGETS} "
                  f"CE={value:.5f} elapsed={seconds:.1f}s", flush=True)
        del logits, loss, batch
    if log["steps"] == STEPS:
        atomic_save(final, model.to("cpu").state_dict(), tensor=True)
        log.update(complete=True, checkpoint_sha256=digest(final))
        atomic_save(record, log)
        print(f"Complete: seed={seed}, checkpoint SHA256={log['checkpoint_sha256']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True, choices=SEEDS)
    ap.add_argument("--device", required=True, choices=["cuda", "mps"])
    ap.add_argument("--stop-after", type=int, default=STEPS)
    args = ap.parse_args()
    if not 1 <= args.stop_after <= STEPS:
        ap.error("--stop-after must be a full-budget update number between 1 and 8655")
    results = args.out / "results"
    weights = args.out / "checkpoints" / "fullbudget"
    results.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    with (weights / f"seed_{args.seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, results, weights)


if __name__ == "__main__":
    main()
