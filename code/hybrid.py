"""Fit a confidence gate on FLORES dev and evaluate frozen configurations on devtest.

Use --root pointing at a directory with data/{train.txt,vocab.json,flores},
results/{transformer.pt,transformer.json} and train_char_model.py. The native
count-trie kernel is compiled in the OS temp directory with a C++17 compiler.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

FEATURES = ["matched_order/6", "log1p(deepest_context_count)", "ngram_top1_mass", "ngram_top3_mass"]
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]
THRESHOLDS = [i / 20 for i in range(21)]
TOLERANCE = 0.005


def kernel():
    source = Path(__file__).with_name("lexicon.cpp")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    binary = Path(tempfile.gettempdir()) / f"cs230_lexicon_{digest}.so"
    if not binary.exists():
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / "lexicon.so"
            flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
            env = os.environ.copy()
            command_line_tools = Path("/Library/Developer/CommandLineTools")
            if sys.platform == "darwin" and command_line_tools.exists():
                env.setdefault("DEVELOPER_DIR", str(command_line_tools))
            subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17",
                            *flags, str(source), "-o", str(staged)], check=True, env=env)
            os.replace(staged, binary)
    lib = ctypes.CDLL(str(binary))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.make_lexicon.argtypes = [ctypes.c_char_p, integer, ctypes.c_char_p, integer]
    lib.make_lexicon.restype = ptr
    lib.delete_lexicon.argtypes = [ptr]
    for fn in (lib.score_last, lib.score_sentence):
        fn.argtypes = [ptr, ctypes.c_char_p, integer, ptr, ptr]
        fn.restype = None
    return lib


class Lexicon:
    def __init__(self, train_text, vocab):
        if vocab[:2] != ["\n", "�"]:
            raise ValueError("expected BOS and UNK to have IDs 0 and 1")
        self.lib = kernel()
        self.size = len(vocab)
        self.handle = self.lib.make_lexicon(train_text.encode("utf-32-le"), len(train_text),
                                            "".join(vocab).encode("utf-32-le"), self.size)

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.delete_lexicon(self.handle)

    def prefix(self, prefix):
        text = "\n" + prefix
        out, features = torch.empty(self.size), torch.empty(4)
        self.lib.score_last(self.handle, text.encode("utf-32-le"), len(text), out.data_ptr(),
                            features.data_ptr())
        return out, features

    def sentence(self, sentence, out, features):
        text = "\n" + sentence
        self.lib.score_sentence(self.handle, text.encode("utf-32-le"), len(text),
                                out.data_ptr(), features.data_ptr())


def neural_weight(features, gate):
    """Map count/confidence features to neural mixture weight using saved coefficients."""
    weight = features.new_tensor(gate["weight"])
    return ((features * weight).sum(-1) + gate["bias"]).sigmoid()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def get_model(root, size):
    sys.path.insert(0, str(root.resolve()))
    from train_char_model import CharTransformer
    a = json.loads((root / "results/transformer.json").read_text())["args"]
    model = CharTransformer(size, a["d"], a["layers"], a["heads"], a["block"], a["dropout"])
    model.load_state_dict(torch.load(root / "results/transformer.pt", map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def run_batches(sents, ids, lexicon, model, index, device, batch):
    # Length buckets limit padding; IDs still address the original aligned sentences.
    order = sorted(ids, key=lambda i: len(sents[i]))
    for offset in range(0, len(order), batch):
        group = order[offset:offset + batch]
        messages = [sents[i] for i in group]
        lengths = [len(s) for s in messages]
        if max(lengths) > model.pos.num_embeddings:
            raise ValueError("evaluation sentence exceeds model context")
        enc = [torch.tensor([index.get(c, 1) for c in s], dtype=torch.long) for s in messages]
        inputs = torch.zeros((len(group), max(lengths)), dtype=torch.long)
        ng = torch.empty((sum(lengths), len(index)))
        feature = torch.empty((sum(lengths), 4))
        start = 0
        for j, (s, seq, n) in enumerate(zip(messages, enc, lengths)):
            inputs[j, 1:n] = seq[:-1]
            lexicon.sentence(s, ng[start:start+n], feature[start:start+n])
            start += n
        logits = model(inputs.to(device))
        valid = torch.arange(max(lengths)).unsqueeze(0) < torch.tensor(lengths).unsqueeze(1)
        logits = logits[valid.to(device)].float()
        logits[:, :2] = -torch.inf
        neural = logits.softmax(-1).to("cpu")
        yield group, lengths, torch.cat(enc), ng, neural, feature


def fit_gate(training):
    x, p_ng, p_neural, sample_weight = (torch.cat(t) for t in zip(*training))
    keep = (p_ng + p_neural) > 0  # OOV targets are permanent misses; both experts assign zero.
    x, p_ng, p_neural, sample_weight = (v[keep].double() for v in (x, p_ng, p_neural, sample_weight))
    sample_weight /= sample_weight.sum()
    mean = (x * sample_weight[:, None]).sum(0)
    std = (((x - mean).square() * sample_weight[:, None]).sum(0)).sqrt().clamp_min(1e-6)
    design = (x - mean) / std
    coef = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([coef, bias], max_iter=60, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-8, tolerance_change=1e-11)
    def objective():
        opt.zero_grad()
        a = (design @ coef + bias).sigmoid()
        prob = a * p_neural + (1 - a) * p_ng
        loss = -(sample_weight * prob.clamp_min(1e-30).log()).sum() + 1e-5 * coef.square().sum()
        loss.backward()
        return loss
    opt.step(objective)
    w = coef.detach() / std
    return {"features": FEATURES, "weight": w.tolist(), "bias": float(bias.detach() - (mean * w).sum()),
            "training": "equal-language weighted mixture NLL; coefficient L2=1e-5 on standardized features",
            "positions_with_in_vocab_targets": len(x)}


def counts(scores, target):
    choices = scores.topk(3, dim=-1).indices
    hit = choices.eq(target.unsqueeze(-1))
    return torch.stack((hit[:, 0], hit.any(-1)), dim=-1)


def mix(ng, nn, alpha):
    return torch.lerp(ng, nn, alpha)


def record(group, lengths, by_method, tables, lang):
    ends = torch.tensor(lengths).cumsum(0)
    starts = ends - torch.tensor(lengths)
    for name, (hits, calls) in by_method.items():
        if isinstance(calls, int):
            calls = torch.full((len(hits),), calls, dtype=torch.int32)
        values = torch.cat((hits.to(torch.int32), calls[:, None]), -1)
        prefix = torch.nn.functional.pad(values.cumsum(0), (0, 0, 1, 0))
        rows = (prefix[ends] - prefix[starts]).tolist()
        store = tables.setdefault(name, {}).setdefault(lang, {})
        for i, n, row in zip(group, lengths, rows):
            store[i] = [n, *row]  # positions, top-1 hits, top-3 hits, neural calls


def summaries(tables):
    out = {}
    for name, per_language in tables.items():
        stats = {}
        for lang, rows in per_language.items():
            n, h1, h3, calls = (sum(col) for col in zip(*rows.values()))
            stats[lang] = {"n": n, "top1_error": 1 - h1/n, "top3_error": 1 - h3/n, "neural_call_rate": calls/n}
        out[name] = {"languages": stats}
        for key in ("top1_error", "top3_error", "neural_call_rate"):
            out[name]["macro_" + key] = sum(s[key] for s in stats.values()) / len(stats)
    return out


def evaluate(data, lexicon, model, index, device, batch, gate, frozen=None):
    selection = frozen is None
    tables = {}
    for lang, sents in data.items():
        ids = [i for i in range(len(sents)) if not selection or i % 5 >= 3]
        for group, lengths, target, ng, nn, features in run_batches(sents, ids, lexicon, model, index, device, batch):
            ng_hits, nn_hits = counts(ng, target), counts(nn, target)
            a = neural_weight(features, gate)
            learned = counts(mix(ng, nn, a[:, None]), target)
            methods = {"ngram": (ng_hits, 0), "transformer": (nn_hits, 1), "learned": (learned, 1)}
            weights = WEIGHTS if selection else [frozen["fixed_weight"]]
            for w in weights:
                label = f"fixed_{w:g}" if selection else "fixed"
                hits = ng_hits if w == 0 else nn_hits if w == 1 else counts(mix(ng, nn, w), target)
                methods[label] = (hits, int(w > 0))
            for threshold in THRESHOLDS if selection else [frozen["threshold"]]:
                call = a >= threshold
                label = f"cascade_{threshold:g}" if selection else "cascade"
                methods[label] = (torch.where(call[:, None], learned, ng_hits), call.int())
            record(group, lengths, methods, tables, lang)
        print(("dev selection" if selection else "devtest") + " " + lang, flush=True)
    return tables


def read_split(root, split):
    return {p.stem: p.read_text(encoding="utf-8").splitlines()
            for p in sorted((root / "data/flores" / split).glob("*.txt"))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--resume-frozen", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    root, out = args.root, args.out
    out.mkdir(exist_ok=True, parents=True)
    vocab = json.loads((root / "data/vocab.json").read_text())
    index = {c: i for i, c in enumerate(vocab)}
    print("Building shared-vocabulary n-gram", flush=True)
    lexicon = Lexicon((root / "data/train.txt").read_text(encoding="utf-8"), vocab)
    model = get_model(root, len(vocab)).to(args.device)
    frozen_path = out / "hybrid_frozen.json"
    if args.resume_frozen:
        frozen = json.loads(frozen_path.read_text())
    else:
        dev = read_split(root, "dev")
        training = []
        for lang, sents in dev.items():
            ids = [i for i in range(len(sents)) if i % 5 < 3]
            lang_n = sum(len(sents[i]) for i in ids)
            for _, _, y, ng, nn, features in run_batches(sents, ids, lexicon, model, index,
                                                          args.device, args.batch):
                row = torch.arange(len(y))
                training.append((features, ng[row, y], nn[row, y], torch.full((len(y),), 1/lang_n)))
            print("gate fit features " + lang, flush=True)
        gate = fit_gate(training)
        del training
        selection = summaries(evaluate(dev, lexicon, model, index, args.device, args.batch, gate))
        fixed = min(WEIGHTS, key=lambda w: selection[f"fixed_{w:g}"]["macro_top3_error"])
        anchor = min(selection[f"fixed_{fixed:g}"]["macro_top3_error"], selection["learned"]["macro_top3_error"])
        eligible = [t for t in THRESHOLDS if selection[f"cascade_{t:g}"]["macro_top3_error"] <= anchor + TOLERANCE]
        if not eligible:
            raise RuntimeError("No learned cascade meets the predeclared error tolerance.")
        threshold = min(eligible, key=lambda t: (selection[f"cascade_{t:g}"]["macro_neural_call_rate"],
                                                  selection[f"cascade_{t:g}"]["macro_top3_error"]))
        frozen = {"fit_split": "FLORES dev aligned zero-based sentence ID mod 5 in [0,1,2]",
                  "selection_split": "FLORES dev aligned zero-based sentence ID mod 5 in [3,4]",
                  "selection": "minimize macro call rate subject to macro top3 error <= best always-on + 0.005",
                  "fixed_grid": WEIGHTS, "threshold_grid": THRESHOLDS,
                  "threshold_comparison": "call neural network iff gate_weight >= threshold",
                  "gate": gate, "fixed_weight": fixed, "threshold": threshold,
                  "best_always_on_selection_error": anchor}
        write_json(out / "hybrid_dev_selection.json", selection)
        write_json(frozen_path, frozen)
        print("FROZEN " + json.dumps(frozen), flush=True)
    test = evaluate(read_split(root, "devtest"), lexicon, model, index, args.device, args.batch, frozen["gate"], frozen)
    write_json(out / "hybrid_devtest.json", summaries(test))
    rows = {method: {lang: [d[i] for i in sorted(d)] for lang, d in by_language.items()}
            for method, by_language in test.items()}
    write_json(out / "hybrid_devtest_sentences.json", {"columns": ["n", "top1_hits", "top3_hits", "calls"], "rows": rows})
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
