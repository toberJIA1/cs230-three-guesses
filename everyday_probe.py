"""Score twelve paired everyday requests and messages with two milestone models.

Usage: PYTHONHASHSEED=0 python everyday_probe.py /path/to/cs230_milestone/code > everyday_results.json
The short phrases below were authored for this illustrative probe. Each position
is scored with its true preceding characters, including spaces and punctuation.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import torch


MESSAGES = [
    ("Can I have some water?", "可以给我一杯水吗？"),
    ("Please turn on the light.", "请把灯打开。"),
    ("I need a break.", "我想休息一下。"),
    ("Could you say that again?", "你能再说一遍吗？"),
    ("Please wait a moment.", "请稍等一下。"),
    ("Yes, that works for me.", "可以，我觉得这样挺好。"),
    ("I would like some tea.", "我想喝点茶。"),
    ("Can you open the window?", "可以把窗户打开吗？"),
    ("I will be there at ten.", "我十点到。"),
    ("Please put my phone here.", "请把我的手机放在这里。"),
    ("Thank you for your help.", "谢谢你帮忙。"),
    ("How was your day?", "你今天过得怎么样？"),
]


@torch.inference_mode()
def score_message(message, model, vocab, index, ngram, tables):
    bos, unk = index["\n"], index["�"]
    inputs = [bos] + [index.get(c, unk) for c in message[:-1]]
    # The Transformer is causal, so one forward pass yields each prefix's prediction.
    logits = model(torch.tensor([inputs]))[0]
    logits[:, [bos, unk]] = -torch.inf
    predictions = logits.topk(3, dim=-1).indices.tolist()
    rows = []
    for i, target in enumerate(message):
        context = ("\n" + message[:i])[-40:]
        baseline = ngram.predict(context, *tables)
        neural = [vocab[j] for j in predictions[i]]
        rows.append({"target": target, "ngram": baseline, "transformer": neural})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("milestone_code", type=Path)
    root = parser.parse_args().milestone_code.resolve()
    sys.path.insert(0, str(root))
    import ngram_baseline
    from train_char_model import CharTransformer

    text = (root / "data/train.txt").read_text(encoding="utf-8")
    train_lines = set(text.splitlines())
    vocab = json.loads((root / "data/vocab.json").read_text(encoding="utf-8"))
    index = {c: i for i, c in enumerate(vocab)}
    config = json.loads((root / "results/transformer.json").read_text())["args"]
    model = CharTransformer(len(vocab), config["d"], config["layers"], config["heads"],
                            config["block"], config["dropout"])
    model.load_state_dict(torch.load(root / "results/transformer.pt",
                                    map_location="cpu", weights_only=True))
    model.eval()
    tables = ngram_baseline.train(text)
    report = {"source": "Author-written illustrative phrases, paired by meaning.",
              "torch_version": str(torch.__version__), "backend": "cpu",
              "pythonhashseed": os.getenv("PYTHONHASHSEED"), "languages": {}}
    for lang, messages in zip(("en", "zh-Hans"), zip(*MESSAGES)):
        counts = {"positions": 0, "ngram_misses": 0, "transformer_misses": 0,
                  "oov_targets": 0, "verbatim_training_lines": 0}
        examples = []
        for message in messages:
            rows = score_message(message, model, vocab, index, ngram_baseline, tables)
            counts["positions"] += len(rows)
            counts["oov_targets"] += sum(c not in index for c in message)
            counts["verbatim_training_lines"] += message in train_lines
            for method in ("ngram", "transformer"):
                counts[method + "_misses"] += sum(r["target"] not in r[method] for r in rows)
            examples.append({"message": message, "predictions": rows})
        report["languages"][lang] = {"counts": counts, "examples": examples}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
