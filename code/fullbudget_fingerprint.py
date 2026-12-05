"""Fingerprint the actual CPU tensors at the start of a full-budget training run.

Run once on each training stack (the trainer's interpreter):
    python -B code/fullbudget_fingerprint.py --root baseline --seed 17 --output fingerprint.json
The canonical hashes depend only on tensor names, shapes, dtypes and values. The
local archive digest associates this reconstruction with the trainer's own log.
"""
import argparse
import ctypes
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys

import torch


BATCH, CONTEXT, STEPS = 64, 512, 8655
EXPECTED = {
    "train_char_model.py": "10e6d247d8780c447bb093eeb367b2f9e7d2e8f40ef41b93070d113521ed3d1d",
    "data/train.txt": "242ea33ed703fdc0513ff5395a638f1cc1768da175711b4bf83b5ea22332c943",
    "data/vocab.json": "7db9eb4312746491b78e7159ae5bf24e2621177b420d3f3b64489dd8502c8bb6",
}


def canonical_tensors(named):
    """Hash a sequence sorted by name, with framed metadata and LE value bytes."""
    if sys.byteorder != "little":
        raise ValueError("The full-budget training stacks require little-endian CPU tensors")
    digest = hashlib.sha256(b"cs230-cpu-tensors-v1\0")
    parts = {}
    for name, tensor in sorted(named.items()):
        values = tensor.detach().cpu().contiguous()
        nbytes = values.numel() * values.element_size()
        desc = json.dumps([name, str(values.dtype), list(values.shape)], separators=(",", ":")).encode()
        raw = ctypes.string_at(values.data_ptr(), nbytes)
        digest.update(len(desc).to_bytes(8, "little"))
        digest.update(desc)
        digest.update(nbytes.to_bytes(8, "little"))
        digest.update(raw)
        parts[name] = hashlib.sha256(raw).hexdigest()
    return digest.hexdigest(), parts


def compare_states(model, other):
    """Compute float64 changes vs a supplied state, counting tied weights once overall."""
    own = model.state_dict()
    if set(other) != set(own):
        raise ValueError("State dictionaries have different keys")
    unique = {name for name, _ in model.named_parameters()}
    total_n, changed, sum_sq, ref_sq, peak = 0, 0, 0.0, 0.0, 0.0
    details = {}
    for name, tensor in own.items():
        if tensor.shape != other[name].shape or tensor.dtype != other[name].dtype:
            raise ValueError(f"Parameter shape or dtype differs at {name}")
        ref = other[name].detach().double()
        delta = tensor.detach().double() - ref
        n = delta.numel()
        sq, base = delta.square().sum().item(), ref.square().sum().item()
        count, maximum = int(torch.count_nonzero(delta)), delta.abs().max().item()
        details[name] = {"values": n, "changed_values": count, "max_abs_diff": maximum,
                         "rms_diff": math.sqrt(sq/n), "reference_rms": math.sqrt(base/n)}
        if name in unique:
            total_n += n
            changed += count
            sum_sq += sq
            ref_sq += base
            peak = max(peak, maximum)
    return {
        "reference_initial_tensor_sha256": canonical_tensors(other)[0],
        "unique_parameters": total_n, "changed_values": changed, "max_abs_diff": peak,
        "rms_diff": math.sqrt(sum_sq / total_n), "reference_rms": math.sqrt(ref_sq / total_n),
        "rms_diff_relative_to_reference_rms": math.sqrt(sum_sq / ref_sq),
        "by_state_key": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--export-initial", type=Path, help="Export the reconstructed CPU state for a peer stack")
    parser.add_argument("--compare-initial", type=Path, help="Compare local initialization to a peer raw state dict")
    parser.add_argument("--comparison-output", type=Path, help="Save numerical tensor comparisons")
    args = parser.parse_args()
    if (args.compare_initial is None) != (args.comparison_output is None):
        parser.error("--compare-initial and --comparison-output must be supplied together")
    for name, expected in EXPECTED.items():
        if hashlib.sha256((args.root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Training input digest mismatch: {name}")
    sys.path.insert(0, str(args.root.resolve()))
    from train_char_model import CharTransformer

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    vocab = json.loads((args.root / "data/vocab.json").read_text(encoding="utf8"))
    corpus_length = len((args.root / "data/train.txt").read_text(encoding="utf8"))
    random = torch.Generator().manual_seed(args.seed)
    offsets = torch.randint(corpus_length - CONTEXT - 1, (STEPS, BATCH), generator=random)
    torch.manual_seed(args.seed)
    model = CharTransformer(len(vocab), 256, 4, 4, CONTEXT, 0.1)
    weights = model.state_dict()
    initial, tensors = canonical_tensors(weights)
    starts, _ = canonical_tensors({"offsets": offsets})
    archive = io.BytesIO()
    torch.save(weights, archive)
    record = {
        "format": "cs230-cpu-tensors-v1: length-framed JSON [name,dtype,shape] and LE tensor bytes in lexical name order",
        "torch": str(torch.__version__), "seed": args.seed, "input_sha256": EXPECTED,
        "corpus_code_points": corpus_length, "n_vocab": len(vocab), "steps": STEPS, "batch": BATCH, "context": CONTEXT,
        "n_offsets": int(offsets.numel()), "samples_first_8": offsets.flatten()[:8].tolist(),
        "initial_tensor_sha256": initial, "offsets_tensor_sha256": starts,
        "initial_tensor_content_sha256_by_name": tensors,
        "local_initial_torch_archive_sha256": hashlib.sha256(archive.getbuffer()).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and json.loads(args.output.read_text()) != record:
        raise ValueError("Existing preflight differs; use a separate output path")
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, args.output)
    if args.export_initial:
        # Identical to the in-memory stream serialized by the training log.
        args.export_initial.parent.mkdir(parents=True, exist_ok=True)
        if args.export_initial.exists():
            if hashlib.sha256(args.export_initial.read_bytes()).hexdigest() != record["local_initial_torch_archive_sha256"]:
                raise ValueError("A different initial-weight export already exists at this path")
        else:
            tmp = args.export_initial.with_suffix(args.export_initial.suffix + ".tmp")
            tmp.write_bytes(archive.getbuffer())
            os.replace(tmp, args.export_initial)
    if args.compare_initial:
        peer = torch.load(args.compare_initial, map_location="cpu", weights_only=True)
        comparison = compare_states(model, peer)
        comparison.update(local_initial_tensor_sha256=initial, seed=args.seed, torch=str(torch.__version__))
        args.comparison_output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.comparison_output.with_suffix(args.comparison_output.suffix + ".tmp")
        tmp.write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf8")
        os.replace(tmp, args.comparison_output)
    print(f"seed={args.seed} init={initial} offsets={starts}")


if __name__ == "__main__":
    main()
