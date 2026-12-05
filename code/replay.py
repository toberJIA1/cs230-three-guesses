"""Batch-one CPU replay of sequential keystrokes using frozen gate settings."""
import argparse
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import torch

from hybrid import Lexicon, get_model, mix, neural_weight, read_split


METHODS = ("ngram", "transformer", "lstm", "fixed", "learned", "cascade")


class Predictor:
    def __init__(self, root, frozen):
        self.vocab = json.loads((root / "data/vocab.json").read_text())
        self.index = {s: i for i, s in enumerate(self.vocab)}
        self.lexicon = Lexicon((root / "data/train.txt").read_text(encoding="utf-8"), self.vocab)
        self.tf = get_model(root, len(self.vocab))
        from train_char_model import CharLSTM
        args = json.loads((root / "results/lstm.json").read_text())["args"]
        self.lstm = CharLSTM(len(self.vocab), args["d"] * 2, 2, args["dropout"]).eval()
        self.lstm.load_state_dict(torch.load(root / "results/lstm.pt", map_location="cpu", weights_only=True))
        self.frozen = frozen

    def transformer(self, prefix):
        window = self.tf.pos.num_embeddings
        ids = ([0] + [self.index.get(c, 1) for c in prefix])[-window:]
        inputs = torch.tensor([ids])
        states = self.tf.tok(inputs) + self.tf.pos(torch.arange(len(ids)))
        for layer in self.tf.blocks:
            states = layer(states)
        return self.tf.head(self.tf.ln(states[:, -1]))[0]

    def predict(self, method, prefix, state=None):
        call = False
        if method == "lstm":
            char_id = self.index.get(prefix[-1], 1) if prefix else 0
            h, state = self.lstm.lstm(self.lstm.tok(torch.tensor([[char_id]])), state)
            scores = self.lstm.head(h[0, 0])
            scores[:2] = -torch.inf
            call = True
        elif method == "transformer":
            scores = self.transformer(prefix)
            scores[:2] = -torch.inf
            call = True
        else:
            scores, features = self.lexicon.prefix(prefix)
            if method == "fixed":
                alpha = self.frozen["fixed_weight"]
                call = alpha > 0
            elif method in ("learned", "cascade"):
                alpha = neural_weight(features, self.frozen["gate"]).item()
                call = method == "learned" or alpha >= self.frozen["threshold"]
            elif method != "ngram":
                raise ValueError(method)
            if call:
                logits = self.transformer(prefix)
                logits[:2] = -torch.inf
                scores = mix(scores, logits.softmax(-1), alpha)
        chars = [self.vocab[i] for i in scores.topk(3).indices.tolist()]
        return chars, state, call


def percentiles(times):
    ordered = sorted(times)
    return {f"p{p}_ms": ordered[math.ceil(p / 100 * len(ordered)) - 1] / 1e6
            for p in (50, 95)}


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--frozen", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pairs", default=4, type=int)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    predictor = Predictor(args.root, json.loads(args.frozen.read_text()))
    dev = read_split(args.root, "dev")
    rng = random.Random(23004)
    sample = rng.sample(range(min(map(len, dev.values()))), args.pairs + 1)
    warmup, ids = sample[0], sample[1:]
    for method in METHODS:
        state = None
        for i in range(min(90, len(dev["en"][warmup]))):
            _, state, _ = predictor.predict(method, dev["en"][warmup][:i], state)
    cases = [(lang, i) for lang in dev for i in ids]
    rng.shuffle(cases)
    raw = {m: [] for m in METHODS}
    calls = dict.fromkeys(METHODS, 0)
    trace_checks = dict.fromkeys(METHODS, 0)
    for lang, sentence_id in cases:
        sentence = dev[lang][sentence_id]
        order = list(METHODS)
        rng.shuffle(order)
        for method in order:
            state = None
            for i, target in enumerate(sentence):
                prefix = sentence[:i]
                start = time.perf_counter_ns()
                chars, state, call = predictor.predict(method, prefix, state)
                elapsed = time.perf_counter_ns() - start
                raw[method].append(elapsed)
                calls[method] += int(call)
                trace_checks[method] += target in chars
    result = {
        "protocol": "Batch one. Model and lexicon resident; from in-memory prefix to three Unicode outputs. CPU float32, one PyTorch intra/inter-op thread, no display or input hardware. Uncached Transformer prefix with last-state output projection. LSTM carries hidden and cell states within sentence.",
        "quantile": "Pooled keystrokes, nearest-rank quantile. Sentence and method order shuffled with seed 23004.",
        "platform": platform.platform(), "python": sys.version.split()[0],
        "torch": str(torch.__version__), "source_split": "FLORES-200 dev", "languages": sorted(dev),
        "warmup_id": warmup, "timed_ids": ids, "sentences_per_method": len(cases),
        "methods": {m: dict(positions=len(ts), calls=calls[m], top3_hits=trace_checks[m],
                            **percentiles(ts)) for m, ts in raw.items()}
    }
    # Check the sequential implementation against batched causal inference on one complete sentence.
    sentence = dev["en"][ids[0]]
    ids_tensor = torch.tensor([[0] + [predictor.index.get(c, 1) for c in sentence[:-1]]])
    for name, model in (("transformer", predictor.tf), ("lstm", predictor.lstm)):
        full = model(ids_tensor)[0]
        full[:, :2] = -torch.inf
        expected = full.topk(3).indices.tolist()
        state = None
        for i, row in enumerate(expected):
            observed, state, _ = predictor.predict(name, sentence[:i], state)
            assert observed == [predictor.vocab[j] for j in row]
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["methods"], indent=2))


if __name__ == "__main__":
    main()
