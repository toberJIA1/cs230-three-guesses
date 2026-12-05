"""Paired evaluation of known-locale and untagged CUDA models on a shared CPU.

See the pre-outcome locale_eval_protocol.json and the external source manifest.
No model or operating point is selected on these benchmarks.
"""
import argparse
from pathlib import Path

import torch

from fullbudget_eval import across_replicas, verify_hash
from hybrid import Lexicon, counts, mix, read_split, run_batches, write_json
from locale_model import LOCALE_IDS, load_locale_model
from locale_train import prepare
from seed_study import confirm, load, make_model, sha


SEEDS = (17, 29, 43)
PARTS = ("bos", "early", "later")
COLUMNS = ("positions", "hits1", "hits3", "oov")
WRONG = "english_tag_fixed"


def fit_bos_prior(root, results):
    corpus, tags, size, audit = prepare(root)
    protocol = load(results / "locale_training_protocol.json")
    if audit != protocol["train_data_audit"]:
        raise ValueError("Training-language metadata do not reproduce the training audit")
    starts = (corpus[:-1] == 0).nonzero().flatten()
    if len(starts) != audit["lines"]:
        raise ValueError("Wrong training line-start count")
    labels = tags[starts].long()
    initial = corpus[starts + 1]
    hist = torch.bincount(labels * size + initial, minlength=len(LOCALE_IDS) * size).reshape(len(LOCALE_IDS), size)
    vocab = load(root / "data/vocab.json")
    result = {}
    for lang, tag in LOCALE_IDS.items():
        vector = hist[tag].tolist()
        ids = sorted(range(2, size), key=lambda idx: (-vector[idx], idx))[:3]
        result[lang] = {"candidate_ids": ids, "candidates": [vocab[i] for i in ids],
                        "candidate_counts": [vector[i] for i in ids], "training_lines": sum(vector),
                        "oov_starts": vector[1]}
    obj = {"tie_break": "higher CC-100 line-initial count, then lower vocabulary ID; BOS/UNK ineligible",
           "by_language": result, "source_line_count": len(starts),
           "locale_labels_sha256": audit["locale_bytes_sha256"], "training_text_sha256": protocol["input_sha256"]["data/train.txt"]}
    confirm(results / "locale_bos_prior.json", obj)
    return result


@torch.inference_mode()
def tagged_probs(model, texts, ids, lengths, index, tag):
    width = max(lengths)
    tokens = torch.zeros((len(ids), width), dtype=torch.long)
    for j, (sid, n) in enumerate(zip(ids, lengths)):
        tokens[j, 1:n] = torch.tensor([index.get(c, 1) for c in texts[sid][:-1]], dtype=torch.long)
    mask = torch.arange(width).unsqueeze(0) < torch.tensor(lengths).unsqueeze(1)
    logits = model(tokens, tag)[mask].float()
    logits[:, :2] = -torch.inf
    return logits.softmax(-1)


@torch.inference_mode()
def score_texts(corpus, index, lex, untagged, tagged, prior, spec, wrong_locale=False):
    rows = {name: {} for name in spec["methods"]}
    if wrong_locale:
        rows[WRONG] = {}
    for lang, texts in corpus.items():
        for store in rows.values():
            store[lang] = [None] * len(texts)
        prior_ids = torch.tensor(prior[lang]["candidate_ids"])
        for group, lengths, y, ng, nn, _ in run_batches(
            texts, list(range(len(texts))), lex, untagged, index, "cpu", 8
        ):
            tagged_nn = tagged_probs(tagged, texts, group, lengths, index, LOCALE_IDS[lang])
            untagged_fixed = counts(mix(ng, nn, .75), y)
            systems = {"untagged_fixed": untagged_fixed, "tagged_fixed": counts(mix(ng, tagged_nn, .75), y),
                       "untagged_transformer": counts(nn, y), "tagged_transformer": counts(tagged_nn, y)}
            size = torch.tensor(lengths)
            ends = size.cumsum(0)
            starts = ends - size
            simple = untagged_fixed.clone()
            matches = y[starts, None] == prior_ids
            simple[starts] = torch.stack((matches[:, 0], matches.any(1)), dim=1)
            systems["bos_only_fixed"] = simple
            if wrong_locale:
                if lang == "en":
                    systems[WRONG] = systems["tagged_fixed"]
                else:
                    english = tagged_probs(tagged, texts, group, lengths, index, LOCALE_IDS["en"])
                    systems[WRONG] = counts(mix(ng, english, .75), y)
            oov = y == 1
            boundaries = torch.stack((starts, starts + size.clamp(max=1), starts + size.clamp(max=5), ends), 1)
            for name, hits in systems.items():
                if bool((hits[:, 1] & oov).any()):
                    raise ValueError("An out-of-vocabulary target was counted as a hit")
                values = torch.stack((torch.ones_like(oov), hits[:, 0], hits[:, 1], oov), 1)
                prefix = torch.nn.functional.pad(values.long().cumsum(0), (0, 0, 1, 0))
                records = (prefix[boundaries[:, 1:]] - prefix[boundaries[:, :-1]]).tolist()
                for sid, data in zip(group, records):
                    rows[name][lang][sid] = data
        print(f"Scored {lang}: {len(texts)} texts", flush=True)
    return rows


def matched_checkpoints(out, root, seed, size):
    res = out / "results"
    control_path = (out / "checkpoints/fullbudget_bridge/seed_17_cuda.pt" if seed == 17
                    else out / f"checkpoints/fullbudget/seed_{seed}.pt")
    control_log = load(res / ("fullbudget_bridge_training_17_cuda.json" if seed == 17 else f"fullbudget_training_{seed}.json"))
    tag_path = out / f"checkpoints/locale/seed_{seed}.pt"
    tag_log = load(res / f"locale_training_{seed}.json")
    for path, run in ((control_path, control_log), (tag_path, tag_log)):
        if (not run["complete"] or run["seed"] != seed or not run["device"].startswith("cuda") or
                run["steps"] != 8655 or run["sampled_targets"] != 283607040 or run["dtype"] != "float32"):
            raise ValueError("Checkpoint pair does not share the complete CUDA FP32 training budget")
        verify_hash(path, run["checkpoint_sha256"])
    if (tag_log["initial_backbone_sha256"] != control_log["initial_weight_sha256"] or
            tag_log["torch"] != control_log["torch"] or tag_log["hardware"] != control_log["hardware"]):
        raise ValueError("Paired CUDA models differ in initial backbone or training stack")
    verify_hash(res / "locale_training_protocol.json", tag_log["protocol_sha256"])
    untagged = make_model(root, size)
    untagged.load_state_dict(torch.load(control_path, map_location="cpu", weights_only=True))
    provenance = {
        "untagged_checkpoint_sha256": control_log["checkpoint_sha256"],
        "tagged_checkpoint_sha256": tag_log["checkpoint_sha256"],
        "matched_initial_backbone_sha256": tag_log["initial_backbone_sha256"],
        "training_torch": tag_log["torch"], "training_device": tag_log["hardware"]["gpu"],
        "sampled_targets_each": tag_log["sampled_targets"],
    }
    return untagged.eval(), load_locale_model(root, tag_path), provenance


def check_archived_control(out, seed, rows):
    results = out / "results"
    suffix = ("fullbudget_bridge_eval_cuda" if seed == 17 else "fullbudget_eval") + f"_sentences_{seed}.json"
    old = load(results / suffix)
    for split in ("flores_devtest", "english_typing"):
        for name, previous in (("untagged_fixed", "fixed"), ("untagged_transformer", "transformer")):
            for lang, sents in rows[split]["rows"][name].items():
                observed = torch.tensor(sents).sum(1)[:, :3]
                expected = torch.tensor(old[split][previous][lang])[:, :3]
                if not torch.equal(observed, expected):
                    raise ValueError(f"Untagged model failed archive check on {split}/{lang}/{name}")
    return sha(results / suffix)


def source_audit(corpus, ids, train_lines, vocab):
    """Keep original aligned ID row order; track exact train overlap and OOV."""
    if set(corpus) - set(LOCALE_IDS) or not ids or len(set(ids)) != len(ids):
        raise ValueError("Unknown locale, empty source, or repeated source ID")
    eligible = set(vocab[2:])
    overlap = set()
    per_lang = {}
    for lang, texts in corpus.items():
        if len(texts) != len(ids) or any(not s or len(s) > 512 for s in texts):
            raise ValueError(f"Unexpected text alignment, empty text or context overflow in {lang}")
        train_ids = [i for i, s in enumerate(texts) if s in train_lines]
        overlap.update(train_ids)
        per_lang[lang] = {"positions": sum(map(len, texts)), "oov_targets": sum(c not in eligible for s in texts for c in s),
                          "duplicate_texts_after_first": len(texts)-len(set(texts)),
                          "exact_train_matches": len(train_ids), "exact_train_overlap_source_ids": [ids[i] for i in train_ids]}
    return {"aligned_ids": ids, "n_aligned_ids": len(ids), "by_language": per_lang,
            "aligned_train_overlap_source_ids": [ids[i] for i in sorted(overlap)],
            "clean_indices": [i for i in range(len(ids)) if i not in overlap]}


def read_massive(folder, manifest):
    meta = load(manifest)
    ids = meta["selected_ids"]
    if len(ids) != 500 or sorted(set(ids)) != ids or set(meta["file_sha256"]) != set(LOCALE_IDS):
        raise ValueError("Unexpected MASSIVE selected-ID or locale manifest")
    texts = {}
    for lang in LOCALE_IDS:
        filename = folder / (lang + ".txt")
        verify_hash(filename, meta["file_sha256"][lang])
        texts[lang] = filename.read_text(encoding="utf8").splitlines()
    return texts, ids


def source_views(data):
    for split in ("flores_devtest", "english_typing", "massive", "massive_unfiltered", "massive_wrong_locale_nonenglish"):
        source = split if not split.startswith("massive") else "massive_unfiltered"
        sample = data[source]
        ids = (sample["audit"]["clean_indices"] if split in ("massive", "massive_wrong_locale_nonenglish")
               else list(range(sample["audit"]["n_aligned_ids"])))
        langs = sorted(sample["rows"]["tagged_fixed"])
        if split == "massive_wrong_locale_nonenglish":
            langs.remove("en")
        yield split, source, ids, langs


def dispersion(values):
    if len(values) == 1:
        return {"mean": values[0], "sample_sd": None, "min": values[0], "max": values[0]}
    return across_replicas(values)


def dataset_stats(runs, ids, langs, methods, contrasts):
    """Measure each trained pair and a paired text interval for the mean over given pairs."""
    if not ids:
        raise ValueError("No eligible test IDs")
    arrays = {m: torch.tensor([[ [d["rows"][m][lang][i] for i in ids] for lang in langs] for d in runs],
                              dtype=torch.int64) for m in methods}
    baseline = arrays[methods[0]][0]
    lengths = baseline[:, :, :, 0]
    oovs = baseline[:, :, :, 3]
    for name, a in arrays.items():
        n, h1, h3, oov = a.unbind(-1)
        if not torch.equal(n, lengths.unsqueeze(0).expand_as(n)) or not torch.equal(oov, oovs.unsqueeze(0).expand_as(oov)):
            raise ValueError(f"Paired target positions or OOV flags differ for {name}")
        if not ((0 <= h1) & (h1 <= h3) & (h3 <= n-oov) & (0 <= oov) & (oov <= n)).all():
            raise ValueError(f"Invalid hit counts for {name}")
    if not (lengths[:, :, 0] == 1).all():
        raise ValueError("Every text needs exactly one BOS target")
    if "bos_only_fixed" in arrays:
        if not torch.equal(arrays["untagged_fixed"][:, :, :, 1:], arrays["bos_only_fixed"][:, :, :, 1:]):
            raise ValueError("Simple locale baseline changed post-BOS predictions")
        strong_bos = arrays["bos_only_fixed"][:, :, :, 0]
        if not torch.equal(strong_bos, strong_bos[0].expand_as(strong_bos)):
            raise ValueError("Count-based BOS results differ by training seed")

    n_ids = len(ids)
    draws = torch.randint(n_ids, (2000, n_ids), generator=torch.Generator().manual_seed(230))
    frequencies = torch.zeros(draws.shape, dtype=torch.float64)
    frequencies.scatter_add_(1, draws, torch.ones_like(frequencies))
    result = {"n_aligned_ids": n_ids, "languages": langs, "positions": int(lengths.sum()),
              "oov_targets": int(oovs.sum()), "strata": {}}
    for part in ("all", *PARTS):
        values = {m: (a.sum(3) if part == "all" else a[:, :, :, PARTS.index(part)]) for m, a in arrays.items()}
        n = values[methods[0]][0, :, :, 0]
        unk = values[methods[0]][0, :, :, 3].sum(1)
        n_lang = n.sum(1)
        if (n_lang == 0).any():
            raise ValueError(f"An entire language has zero positions for stratum {part}")
        den = frequencies @ n.double().T
        lang_metrics = {lang: {"positions": int(n_lang[j]), "oov_targets": int(unk[j]),
                               "top3_error": {}, "fewer_misses_per_1000": {}} for j, lang in enumerate(langs)}
        aggregates = {}
        for m, a in values.items():
            error = 1 - (a[:, :, :, 2].sum(2).double() / n_lang)
            top1 = 1 - (a[:, :, :, 1].sum(2).double() / n_lang)
            stats = dispersion(error.mean(1).tolist())
            stats["top1_error_mean"] = top1.mean().item()
            aggregates[m] = stats
            for j, lang in enumerate(langs):
                lang_metrics[lang]["top3_error"][m] = error[:, j].mean().item()
        effects = {}
        for a, b in contrasts:
            key = f"{a}_vs_{b}"
            per_id_gain = values[a][:, :, :, 2] - values[b][:, :, :, 2]
            by_lang = 1000 * per_id_gain.sum(2).double() / n_lang
            est = dispersion(by_lang.mean(1).tolist())
            # Linear in the hit difference for shared positions: mean over the same fitted seeds in every text draw.
            candidates = (1000 * (frequencies @ per_id_gain.double().mean(0).T)) / den
            candidates.masked_fill_(den == 0, float("nan"))
            boot = candidates.nanmean(1)
            boot = boot[torch.isfinite(boot)]
            if len(boot) != len(frequencies):
                raise ValueError(f"Resample with no scored text at all: {part}/{key}")
            est["paired_text_ci95"] = torch.quantile(boot, boot.new_tensor([.025, .975])).tolist()
            effects[key] = est
            for j, lang in enumerate(langs):
                lang_metrics[lang]["fewer_misses_per_1000"][key] = by_lang[:, j].mean().item()
        result["strata"][part] = {"positions": int(n_lang.sum()), "oov_targets": int(unk.sum()),
                                  "by_language": lang_metrics, "methods": aggregates, "contrasts": effects}
    return result


def scores(archives, spec):
    results = {}
    for split, source, ids, langs in source_views(archives[0]):
        if split == "massive_wrong_locale_nonenglish":
            methods = ["tagged_fixed", WRONG]
            contrasts = [methods]
        else:
            methods, contrasts = spec["methods"], spec["contrasts"]
        if split == "massive_unfiltered" and ids == archives[0][source]["audit"]["clean_indices"]:
            results[split] = results["massive"]
            continue
        results[split] = dataset_stats([a[source] for a in archives], ids, langs, methods, contrasts)
    return results


def score(args):
    r = args.out / "results"
    spec = load(r / "locale_eval_protocol.json")
    pinned = load(r / "locale_eval_inputs.json")
    verify_hash(r / "locale_eval_protocol.json", pinned["locale_eval_protocol_sha256"])
    verify_hash(args.massive_manifest, pinned["massive_manifest_sha256"])
    train_spec = r / "locale_training_protocol.json"
    verify_hash(train_spec, spec["training_protocol_sha256"])
    for line in (args.out / "baseline/data.sha256").read_text().splitlines():
        digest, rel = line.split(maxsplit=1)
        verify_hash(args.root / Path(rel).relative_to("baseline"), digest)
    vocab = load(args.root / "data/vocab.json")
    prior = fit_bos_prior(args.root, r)
    verify_hash(r / "locale_bos_prior.json", pinned["bos_prior_sha256"])
    train_text = (args.root / "data/train.txt").read_text(encoding="utf8")
    train_lines = set(train_text.splitlines())
    lex = Lexicon(train_text, vocab)
    del train_text
    index = {c: i for i, c in enumerate(vocab)}
    untagged, tagged, provenance = matched_checkpoints(args.out, args.root, args.seed, len(vocab))
    major, aligned_ids = read_massive(args.massive_dir, args.massive_manifest)
    # York release has no blank, duplicate, or train-identical phrases in the published protocol.
    from typing_transfer import SOURCE, verified_bytes
    york = verified_bytes(args.phrases, SOURCE["source_sha256"]).decode("ascii").splitlines()
    if len(york) != len(set(york)) or len(york) != 500 or sum(map(len, york)) != 14310:
        raise ValueError("Expected the complete 500-phrase York release")
    datasets = {}
    for split, corpus, ids in (("flores_devtest", read_split(args.root, "devtest"), list(range(1012))),
                               ("english_typing", {"en": york}, list(range(500))),
                               ("massive_unfiltered", major, aligned_ids)):
        audit = source_audit(corpus, ids, train_lines, vocab)
        if split != "massive_unfiltered" and audit["aligned_train_overlap_source_ids"]:
            raise ValueError(f"Previously guaranteed clean evaluation now overlaps training: {split}")
        rows = score_texts(corpus, index, lex, untagged, tagged, prior, spec, wrong_locale=split.startswith("massive"))
        datasets[split] = {"audit": audit, "rows": rows}
    provenance["untagged_archive_sha256"] = check_archived_control(args.out, args.seed, datasets)
    counts_file = r / f"locale_eval_sentences_{args.seed}.json"
    write_json(counts_file, {"seed": args.seed, "columns": list(COLUMNS), "strata": list(PARTS), "datasets": datasets})
    metrics = scores([datasets], spec)
    write_json(r / f"locale_eval_{args.seed}.json", {
        "seed": args.seed, **provenance, "evaluation_device": "cpu",
        "locale_eval_protocol_sha256": sha(r/"locale_eval_protocol.json"),
        "input_freeze_sha256": sha(r/"locale_eval_inputs.json"),
        "locale_training_protocol_sha256": sha(train_spec), "massive_manifest_sha256": sha(args.massive_manifest),
        "bos_prior_sha256": sha(r/"locale_bos_prior.json"), "count_file": counts_file.name,
        "count_file_sha256": sha(counts_file), "datasets": metrics,
    })
    print(f"Scored verified native CUDA pair seed {args.seed}", flush=True)


def summarize(out):
    r = out / "results"
    spec = load(r / "locale_eval_protocol.json")
    records, raw, all_audits = [], [], None
    for seed in spec["seeds"]:
        d = load(r / f"locale_eval_{seed}.json")
        if d["seed"] != seed or spec["training_protocol_sha256"] != d["locale_training_protocol_sha256"]:
            raise ValueError("Seed or training protocol mismatch")
        for name, key in (("locale_eval_protocol.json", "locale_eval_protocol_sha256"),
                          ("locale_eval_inputs.json", "input_freeze_sha256"),
                          ("massive_manifest.json", "massive_manifest_sha256"),
                          ("locale_bos_prior.json", "bos_prior_sha256")):
            verify_hash(r / name, d[key])
        verify_hash(r/d["count_file"], d["count_file_sha256"])
        record = load(r/d["count_file"])
        if record["seed"] != seed or record["columns"] != list(COLUMNS) or record["strata"] != list(PARTS):
            raise ValueError("Unexpected per-ID count archive")
        audits = {split: obj["audit"] for split,obj in record["datasets"].items()}
        if all_audits is not None and audits != all_audits:
            raise ValueError("Input IDs, exact train overlaps or vocabulary counts changed between seeds")
        all_audits = audits
        records.append(d)
        raw.append(record["datasets"])
    if any(len({d[k] for d in records}) != len(spec["seeds"]) for k in
           ("untagged_checkpoint_sha256", "tagged_checkpoint_sha256", "matched_initial_backbone_sha256")):
        raise ValueError("Independent seed pairs must have distinct initial and final weights")
    result = scores(raw, spec)
    write_json(r/"locale_eval_summary.json", {
        "seeds": spec["seeds"], "protocol_sha256": sha(r/"locale_eval_protocol.json"),
        "training_protocol_sha256": spec["training_protocol_sha256"],
        "input_freeze_sha256": sha(r/"locale_eval_inputs.json"),
        "massive_manifest_sha256": records[0]["massive_manifest_sha256"],
        "bos_prior_sha256": records[0]["bos_prior_sha256"], "source_audits": all_audits,
        "by_seed_files": {str(d["seed"]):f"locale_eval_{d['seed']}.json" for d in records},
        "signed_effect": "Positive = left model makes fewer top-3 misses per 1,000 targets within the named stratum.",
        "uncertainty": spec["uncertainty"], "datasets": result,
    })
    print("Completed all three matched-CUDA locale pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    fit = sub.add_parser("prior")
    fit.add_argument("--root", required=True, type=Path)
    fit.add_argument("--out", required=True, type=Path)
    run = sub.add_parser("score")
    run.add_argument("--root", required=True, type=Path)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--phrases", required=True, type=Path)
    run.add_argument("--massive-dir", required=True, type=Path)
    run.add_argument("--massive-manifest", required=True, type=Path)
    run.add_argument("--seed", type=int, choices=SEEDS, required=True)
    run.add_argument("--threads", type=int, default=2)
    sub.add_parser("summarize").add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(getattr(args, "threads", 2))
    if args.phase == "prior":
        fit_bos_prior(args.root, args.out / "results")
    elif args.phase == "score":
        score(args)
    else:
        summarize(args.out)


if __name__ == "__main__":
    main()
