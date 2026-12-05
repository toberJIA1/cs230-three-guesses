"""One paired seed across training stacks, evaluated on a common CPU.

Score the extra CUDA seed 17 after transferring its completed training log and
weights to the study directory. Then summarize after the primary MPS 17 has
also been evaluated. The three-seed replication series remains separate.
"""
import argparse
from pathlib import Path

import torch

from fullbudget_eval import score_checkpoint, score_metrics, verify_hash
from hybrid import write_json
from seed_study import load, sha


SEED = 17
CUDA_PREFIX = "fullbudget_bridge_eval_cuda"


def plans(results):
    original = load(results / "fullbudget_protocol_17.json")
    extra = load(results / "fullbudget_bridge_training_protocol_17_cuda.json")
    # Environment-specific machinery can differ. These recorded experimental
    # choices must agree to compare the two fixed-budget training stacks.
    keys = ("seed", "input_sha256", "steps", "batch", "context", "sampled_targets",
            "layers", "width", "heads", "dropout", "optimizer", "adam_betas",
            "weight_decay", "gradient_clip", "loss", "warmup_steps", "peak_lr",
            "schedule", "precision", "sampling", "evaluation")
    for key in keys:
        if original[key] != extra[key]:
            raise ValueError(f"Training comparison differs in {key}")
    if (original["seed"], original["steps"], original["sampled_targets"]) != (SEED, 8655, 283607040):
        raise ValueError("Unexpected bridge budget or seed")
    return original, extra


def bridge_data(out):
    results = out / "results"
    spec = load(results / "fullbudget_bridge_protocol.json")
    verify_hash(results / "fullbudget_eval_protocol.json", spec["reference_eval_protocol_sha256"])
    plans(results)
    return results, spec


def score_cuda(args):
    results, _ = bridge_data(args.out)
    args.seed = SEED
    args.training_log = results / "fullbudget_bridge_training_17_cuda.json"
    args.checkpoint = args.out / "checkpoints/fullbudget_bridge/seed_17_cuda.pt"
    if not load(args.training_log)["device"].startswith("cuda"):
        raise ValueError("Extra bridge checkpoint must have been trained on CUDA")
    score_checkpoint(args, artifact_prefix=CUDA_PREFIX)


def paired_effects(mps, cuda, spec, methods):
    if mps["ngram"] != cuda["ngram"]:
        raise ValueError("Count baseline or aligned texts differ between bridge checkpoints")
    rows = {"ngram": mps["ngram"]}
    pairs = []
    for name in methods:
        for label, data in (("mps", mps), ("cuda", cuda)):
            rows[f"{label}_{name}"] = data[name]
        if name in ("cascade", "mass", "benefit"):
            for lang, mps_rows in mps[name].items():
                if [row[3] for row in mps_rows] != [row[3] for row in cuda[name][lang]]:
                    raise ValueError(f"Frozen routing decisions changed for {name} ({lang})")
        pairs.append((f"mps_{name}", f"cuda_{name}"))
    metrics = score_metrics(rows, spec, pairs)
    table = {}
    for name, (left, right) in zip(methods, pairs):
        mps_err, cuda_err = (metrics["methods"][k]["top3_error"] for k in (left, right))
        # A saved hit by MPS over CUDA is an additional miss incurred by CUDA.
        delta = metrics["contrasts"][f"{left}_vs_{right}"]
        if abs(1000 * (cuda_err - mps_err) - delta["fewer_misses_per_1000"]) > 1e-8:
            raise ValueError("Sign/scale mismatch in cross-stack effect")
        table[name] = {
            "mps_top3_error": mps_err, "cuda_top3_error": cuda_err,
            "additional_cuda_misses_per_1000": delta["fewer_misses_per_1000"],
            "paired_text_ci95": delta["text_ci95"],
        }
    return {"methods": table}


def summarize(out):
    results, spec = bridge_data(out)
    files = {
        "mps": ("fullbudget_eval_17.json", "fullbudget_training_17.json", "checkpoints/fullbudget/seed_17.pt"),
        "cuda": (f"{CUDA_PREFIX}_17.json", "fullbudget_bridge_training_17_cuda.json",
                 "checkpoints/fullbudget_bridge/seed_17_cuda.pt"),
    }
    stacks, fps, all_rows = {}, {}, {}
    for backend, (evaluation, training, checkpoint) in files.items():
        metric, log = load(results / evaluation), load(results / training)
        fp_path = results / f"fullbudget_bridge_fingerprint_17_{backend}.json"
        fp = load(fp_path)
        if (not log["complete"] or log["seed"] != SEED or fp["seed"] != SEED or
                metric["seed"] != SEED or metric["device_evaluated"] != "cpu" or
                not metric["device_trained"].startswith(backend) or
                metric["protocol_sha256"] != spec["reference_eval_protocol_sha256"] or
                fp["torch"] != log["torch"] or fp["n_offsets"] != 8655 * 64 or
                fp["local_initial_torch_archive_sha256"] != log["initial_weight_sha256"]):
            raise ValueError(f"Unexpected training, evaluation or fingerprint provenance: {backend}")
        if metric["checkpoint_sha256"] != log["checkpoint_sha256"]:
            raise ValueError(f"Completed weight digest differs from evaluation: {backend}")
        verify_hash(out / checkpoint, log["checkpoint_sha256"])
        rows_file = results / metric["sentence_count_file"]
        verify_hash(rows_file, metric["sentence_count_sha256"])
        all_rows[backend] = load(rows_file)
        stacks[backend] = {
            "torch": log["torch"], "device": log["device"], "hardware": log["hardware"],
            "checkpoint_sha256": log["checkpoint_sha256"], "selected_weight": metric["selected_weight"],
            "sentence_count_file": rows_file.name, "sentence_count_sha256": metric["sentence_count_sha256"],
        }
        fps[backend] = {k: fp[k] for k in ("initial_tensor_sha256", "offsets_tensor_sha256",
                                            "local_initial_torch_archive_sha256")}
    fingerprints = {
        **fps, "initial_tensors_identical": fps["mps"]["initial_tensor_sha256"] == fps["cuda"]["initial_tensor_sha256"],
        "offsets_identical": fps["mps"]["offsets_tensor_sha256"] == fps["cuda"]["offsets_tensor_sha256"],
    }
    difference_path = results / "fullbudget_bridge_init_difference_17.json"
    difference = load(difference_path)
    if (difference["seed"] != SEED or difference["torch"] != stacks["cuda"]["torch"] or
            difference["local_initial_tensor_sha256"] != fps["cuda"]["initial_tensor_sha256"] or
            difference["reference_initial_tensor_sha256"] != fps["mps"]["initial_tensor_sha256"]):
        raise ValueError("Numerical comparison does not describe these two native initializations")
    if (difference["changed_values"] == 0) != fingerprints["initial_tensors_identical"]:
        raise ValueError("Numerical change count and raw-tensor fingerprints disagree")
    fingerprints.update({k: difference[k] for k in ("max_abs_diff", "rms_diff", "rms_diff_relative_to_reference_rms",
                                                     "changed_values", "unique_parameters")})
    fingerprints["difference_file_sha256"] = sha(difference_path)
    methods = ["transformer", *spec["secondary_methods"]]
    effects = {
        split: paired_effects(all_rows["mps"][split], all_rows["cuda"][split], shape, methods)
        for split, shape in spec["datasets"].items()
    }
    write_json(results / "fullbudget_bridge_summary.json", {
        "seed": SEED, "paired_seeds": 1, "bridge_protocol_sha256": sha(results / "fullbudget_bridge_protocol.json"),
        "primary_eval_protocol_sha256": spec["reference_eval_protocol_sha256"],
        "stacks": stacks, "fingerprints": fingerprints, "evaluation": effects,
        "signed_effect": spec["signed_effect"], "paired_ci_scope": spec["uncertainty"],
        "training_inference_scope": spec["scope"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    score = commands.add_parser("score")
    score.add_argument("--root", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--phrases", type=Path, required=True)
    score.add_argument("--threads", type=int, default=2)
    commands.add_parser("summarize").add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(getattr(args, "threads", 2))
    if args.mode == "score":
        score_cuda(args)
    else:
        summarize(args.out)


if __name__ == "__main__":
    main()
