"""Continue both matched CUDA parents. Run under the workstation memory guard."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from fullbudget_train import BATCH, CONTEXT, atomic_save
from locale_model import make_locale_model
from locale_train import digest, prepare


def restore(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def train(arm, data, starts, args, plan):
    corpus, tags, size, _ = data
    tagged = arm == "tagged"
    prefix = args.tagged if tagged else args.untagged
    parent = prefix / "seed_17.pt"
    if digest(parent) != plan[arm + "_parent_sha256"]:
        raise ValueError(f"Unexpected parent: {parent}")
    model = make_locale_model(args.root, size)
    if not tagged:
        model = model.base
    model.cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=.0001, betas=(.9, .95), weight_decay=.1, foreach=False)
    out = args.out
    resume = out / f"{arm}.restart.pt"
    manifest = digest(args.protocol)
    step0 = 0
    if resume.exists():
        state = restore(resume)
        if state["protocol_sha256"] != manifest:
            raise ValueError("Continuation protocol mismatch")
        step0 = state["step"]
    else:
        state = restore(prefix / "seed_17.restart.pt")
        if state["log"]["steps"] != plan["parent_steps"] or state["log"]["seed"] != plan["seed"]:
            raise ValueError("Unexpected parent budget or seed")
        weights = restore(parent)
        if state["model"].keys() != weights.keys() or any(
                not torch.equal(tensor, weights[key]) for key, tensor in state["model"].items()):
            raise ValueError("Parent restart differs from published model")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["device_rng"])
    del state
    columns = torch.arange(CONTEXT + 1)
    for step in range(step0 + 1, plan["extra_steps"] + 1):
        loc = starts[step - 1, :, None] + columns
        batch = corpus[loc].cuda()
        lr = .00001 + .000045 * (1 + math.cos(math.pi * (step - 1) / (plan["extra_steps"] - 1)))
        for group in opt.param_groups:
            group["lr"] = lr
        x = batch[:, :-1]
        logits = model(x, tags[loc[:, :-1]].long().cuda()) if tagged else model(x)
        loss = F.cross_entropy(logits.reshape(-1, size), batch[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step == 1 or step % 256 == 0 or step in plan["snapshots"]:
            ce = loss.item()
            if not math.isfinite(ce):
                raise ValueError("Nonfinite training loss")
            print(f"{arm} {step}/{plan['extra_steps']} train_ce={ce:.5f}", flush=True)
            if step in plan["snapshots"]:
                weights = {k: v.cpu() for k, v in model.state_dict().items()}
                path = out / f"{arm}_{step}.pt"
                atomic_save(path, weights, tensor=True)
                atomic_save(path.with_suffix(".json"), dict(protocol_sha256=manifest, arm=arm,
                    extra_steps=step, total_steps=step+plan["parent_steps"], checkpoint_sha256=digest(path),
                    sampled_targets=(step+plan["parent_steps"])*BATCH*CONTEXT,
                    window_sha256=hashlib.sha256(starts.numpy().tobytes()).hexdigest()))
            atomic_save(resume, dict(model=model.state_dict(), optimizer=opt.state_dict(),
                cpu_rng=torch.get_rng_state(), device_rng=torch.cuda.get_rng_state(), step=step,
                protocol_sha256=manifest), tensor=True)
        del logits, loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "protocol", "untagged", "tagged", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.protocol.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = prepare(args.root)
    generator = torch.Generator().manual_seed(plan["window_seed"])
    starts = torch.randint(len(data[0])-CONTEXT-1, (plan["extra_steps"], BATCH), generator=generator)
    for arm in ("untagged", "tagged"):
        train(arm, data, starts, args, plan)


if __name__ == "__main__":
    main()
