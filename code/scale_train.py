"""Run the registered web-data and domain-mixture training pairs on one CUDA GPU."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from fullbudget_train import atomic_save
from locale_model import LOCALES, make_locale_model
from locale_train import digest


def read_json(path):
    return json.loads(path.read_text())


def load_streams(folder, manifest, size, context):
    chunks, starts, widths = [], [], []
    cursor = 0
    for source in ("web", "command"):
        for lang in LOCALES:
            path = folder / f"{lang}.{source}.u16"
            meta = manifest["languages"][lang][source]
            if digest(path) != meta["sha256"] or path.stat().st_size != 2 * meta["tokens"]:
                raise ValueError(f"Input mismatch: {path.name}")
            v = torch.from_file(str(path), size=meta["tokens"], dtype=torch.int16)
            if v.min().item() < 0 or v.max().item() >= size:
                raise ValueError("Token ID outside vocabulary")
            chunks.append(v)
            starts.append(cursor)
            widths.append(len(v) - context)
            cursor += len(v)
    return torch.cat(chunks).cuda(), torch.tensor(starts), torch.tensor(widths)


def learning_rate(step, horizon):
    if step <= 512:
        return .0001 + .0002*(step-1)/511
    return .00003 + .000135*(1+math.cos(math.pi*(step-512)/(horizon-512)))


def fit(args, plan, data, size, seed, arm, target, cutoff):
    tag = f"{arm}_{seed}"
    run = args.out / tag
    run.mkdir(exist_ok=True)
    final = run / f"{target}.json"
    snapshot = run / f"{target}.pt"
    resume = run / "resume.pt"
    phash = digest(args.protocol)
    if final.exists():
        meta = read_json(final)
        if meta["protocol_sha256"] != phash or digest(snapshot) != meta["checkpoint_sha256"]:
            raise ValueError("Existing milestone failed validation")
        return True
    model = make_locale_model(args.root, size).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=.0001, betas=(.9,.95), weight_decay=.1, foreach=False)
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["identity"] != (phash, arm, seed):
            raise ValueError("Wrong continuation")
        first = state["step"]
    else:
        first = 0
        path = args.parents / f"seed_{seed}.pt"
        if digest(path) != plan["parent_sha256"][str(seed)]:
            raise ValueError("Wrong source model")
        original = torch.load(path, map_location="cpu", weights_only=True)
        state = torch.load(args.parents/f"seed_{seed}.restart.pt", map_location="cpu", weights_only=True)
        if state["log"]["steps"] != plan["parent_steps"] or state["log"]["seed"] != seed or any(
                not torch.equal(v, state["model"][k]) for k,v in original.items()):
            raise ValueError("Parent restart disagrees with original model")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["device_rng"])
    del state
    tokens, offsets, widths = data
    n, c = plan["batch"], plan["context"]
    cols = torch.arange(c+1,device="cuda")
    source = torch.zeros(n,dtype=torch.long)
    if arm == "mixed":
        source[:plan["command_rows_per_mixed_batch"]] = len(LOCALES)
    generator = torch.Generator()
    def save(step):
        atomic_save(resume,dict(identity=(phash,arm,seed),step=step,model=model.state_dict(),
            optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),device_rng=torch.cuda.get_rng_state()),tensor=True)
    print(f"start {tag} {first} -> {target}",flush=True)
    for step in range(first+1,target+1):
        generator.manual_seed(20261204000000 + seed*1000000 + step)
        langs = torch.randint(len(LOCALES),(n,),generator=generator)
        u = torch.rand(n,dtype=torch.float64,generator=generator)
        streams = langs + source
        starts = offsets[streams] + (u*widths[streams]).long()
        batch = tokens[starts.cuda()[:,None]+cols].long()
        logits = model(batch[:,:-1],langs.cuda()[:,None])
        loss = F.cross_entropy(logits.flatten(0,1),batch[:,1:].reshape(-1))
        opt.param_groups[0]["lr"] = learning_rate(step,plan.get("lr_horizon_steps",plan["additional_steps"][-1]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step==first+1 or step%512==0 or step==target:
            ce=loss.item()
            if not math.isfinite(ce):
                raise ValueError("Nonfinite loss")
            print(f"{tag} step={step} training_ce={ce:.5f} lr={opt.param_groups[0]['lr']:.7f}",flush=True)
            if time.time() >= cutoff and step < target:
                save(step)
                return False
            if step%2048==0 and step!=target:
                save(step)
        del logits,loss
    # Save model and optimizer before publishing the small ready marker. A retry
    # after either write rebuilds the identical snapshot from the optimizer state.
    atomic_save(snapshot,{k:v.cpu() for k,v in model.state_dict().items()},tensor=True)
    save(target)
    atomic_save(final,dict(arm=arm,seed=seed,additional_steps=target,
        additional_targets=target*n*c,device=torch.cuda.get_device_name(),
        parent_sha256=plan["parent_sha256"][str(seed)],protocol_sha256=phash,
        checkpoint_sha256=digest(snapshot)))
    return True


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","parents","data","protocol","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--replay-through", type=int, help="Reproduce through a registered milestone independently of the original course deadline.")
    args=cli.parse_args()
    plan=read_json(args.protocol)
    milestones=plan["additional_steps"]
    cutoff=datetime.fromisoformat(plan["cutoff"]).timestamp()
    if args.replay_through is not None:
        if args.replay_through not in milestones:
            cli.error("--replay-through must name a registered milestone")
        milestones=[s for s in milestones if s<=args.replay_through]
        cutoff=float("inf")
    manifest=read_json(args.data/"manifest.json")
    if digest(args.data/"manifest.json")!=plan["data_manifest_sha256"] or digest(
            args.root/"data/vocab.json")!=manifest["vocabulary_sha256"]:
        raise ValueError("Input manifest or vocabulary mismatch")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    size=len(read_json(args.root/"data/vocab.json"))
    data=load_streams(args.data,manifest,size,plan["context"])
    args.out.mkdir(parents=True,exist_ok=True)
    for target in milestones:
        for seed in plan["seeds"]:
            for arm in plan["arms"]:
                if time.time() >= cutoff or not fit(args,plan,data,size,seed,arm,target,cutoff):
                    atomic_save(args.out/"stop.json",dict(reason="time cutoff",current=[target,seed,arm]))
                    return
    atomic_save(args.out/"stop.json",dict(reason="requested milestones complete",last_step=milestones[-1]))


if __name__=="__main__":
    main()
