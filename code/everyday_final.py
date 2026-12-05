"""Apply frozen final systems to a paired, author-written everyday phrase set.

Example from cs230_final:
  python code/everyday_final.py --root /path/to/milestone/code
The optional --phrases points to a Python file defining MESSAGES, a list of
(English, simplified Chinese) pairs. The routing and mixture settings come
from the configuration used for the FLORES-200 devtest report.
"""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import torch

from hybrid import Lexicon, get_model, mix, neural_weight, write_json


def load_messages(path):
    spec = spec_from_file_location("phrase_source", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MESSAGES


@torch.inference_mode()
def predictions(message, model, lexicon, vocab, index, frozen):
    ids = [index.get(c, 1) for c in message]
    inputs = torch.tensor([[0] + ids[:-1]])
    logits = model(inputs)[0]
    logits[:, :2] = -torch.inf
    neural = logits.softmax(-1)
    rows = []
    for i, (next_char, prob) in enumerate(zip(message, neural)):
        ng, features = lexicon.prefix(message[:i])
        alpha = neural_weight(features, frozen["gate"])
        call = alpha.item() >= frozen["threshold"]
        learned = mix(ng, prob, alpha)
        scores = {"ngram": ng, "transformer": prob, "fixed": mix(ng, prob, frozen["fixed_weight"]),
                  "learned": learned, "cascade": learned if call else ng}
        choices = {k: [vocab[j] for j in score.topk(3).indices.tolist()] for k, score in scores.items()}
        rows.append({"prefix": message[:i], "target": next_char, "candidates": choices,
                     "cascade_called_neural": call})
    return rows


def main():
    code_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--phrases", type=Path, default=code_root / "everyday_probe.py")
    ap.add_argument("--frozen", type=Path, default=code_root / "results/hybrid_frozen.json")
    ap.add_argument("--output", type=Path, default=code_root / "results/everyday_final.json")
    args = ap.parse_args()
    torch.set_num_threads(1)
    messages = load_messages(args.phrases)
    frozen = json.loads(args.frozen.read_text())
    vocab = json.loads((args.root / "data/vocab.json").read_text())
    index = {c: i for i, c in enumerate(vocab)}
    train = (args.root / "data/train.txt").read_text(encoding="utf-8")
    exact = set(train.splitlines())
    lexicon = Lexicon(train, vocab)
    model = get_model(args.root, len(vocab))
    results = {"source": "Author-written illustrative phrases, paired by meaning.",
               "frozen": frozen, "languages": {}}
    for lang, texts in zip(("en", "zh-Hans"), zip(*messages)):
        examples = []
        misses = {m: 0 for m in ["ngram", "transformer", "fixed", "learned", "cascade"]}
        calls = positions = oov = overlaps = 0
        for phrase in texts:
            rows = predictions(phrase, model, lexicon, vocab, index, frozen)
            for r in rows:
                for method in misses:
                    misses[method] += int(r["target"] not in r["candidates"][method])
                calls += int(r["cascade_called_neural"])
                positions += 1
                oov += int(r["target"] not in index)
            overlaps += int(phrase in exact)
            examples.append({"message": phrase, "positions": rows})
        results["languages"][lang] = {"sentences": len(examples), "positions": positions,
                                     "oov_targets": oov, "verbatim_training_lines": overlaps,
                                     "misses": misses, "cascade_neural_calls": calls,
                                     "examples": examples}
    write_json(args.output, results)


if __name__ == "__main__":
    main()
