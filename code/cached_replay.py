"""Exact, append-only cached inference; replay all systems on identical CPU traces.

The selective decoder defers skipped inputs until the next neural call. All layers
then process the missing positions as one causal chunk before the current output.
"""
import argparse
import json
import platform
import random
import time
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

from hybrid import mix, neural_weight, read_split, write_json
from replay import METHODS as BASE_METHODS, Predictor, percentiles
from benefit_router import make_scorer

METHODS = (*BASE_METHODS, "mass", "benefit")


class StreamingTransformer:
    def __init__(self, model, index, input_bias=None):
        self.model = model
        self.index = index
        self.input_bias = input_bias
        self.capacity, width = model.pos.weight.shape
        self.keys, self.values = [], []
        for block in model.blocks:
            shape = (1, block.heads, self.capacity, width // block.heads)
            self.keys.append(model.tok.weight.new_empty(shape))
            self.values.append(model.tok.weight.new_empty(shape))
        self.positions = torch.arange(self.capacity)
        self.reset()

    def reset(self):
        self.prefix = None
        self.logits = None
        self.length = self.processed = 0

    def advance(self, prefix):
        if self.prefix is not None and prefix == self.prefix:
            return self.logits.clone()
        if (self.prefix is None or len(prefix) + 1 > self.capacity
                or not prefix.startswith(self.prefix)):
            ids = ([0] + [self.index.get(c, 1) for c in prefix])[-self.capacity:]
            self.length = 0  # resetting preserves the learned absolute position indices
        else:
            ids = [self.index.get(c, 1) for c in prefix[len(self.prefix):]]
        start, stop = self.length, self.length + len(ids)
        pos = self.positions[start:stop]
        states = self.model.tok(torch.tensor([ids])) + self.model.pos(pos)
        if self.input_bias is not None:
            states = states + self.input_bias
        mask = None
        if len(ids) > 1:
            mask = self.positions[:stop].unsqueeze(0) <= pos.unsqueeze(1)
        for depth, layer in enumerate(self.model.blocks):
            qkv = layer.qkv(layer.ln1(states))
            q, k, v = (t.reshape(1, len(ids), layer.heads, -1).transpose(1, 2)
                       for t in qkv.chunk(3, dim=-1))
            self.keys[depth][:, :, start:stop].copy_(k)
            self.values[depth][:, :, start:stop].copy_(v)
            attended = F.scaled_dot_product_attention(q, self.keys[depth][:, :, :stop],
                                                       self.values[depth][:, :, :stop], attn_mask=mask)
            states = states + layer.proj(attended.transpose(1, 2).reshape_as(states))
            states = states + layer.mlp(layer.ln2(states))
        self.length, self.prefix = stop, prefix
        self.processed += len(ids)
        self.logits = self.model.head(self.model.ln(states[:, -1]))[0]
        return self.logits.clone()  # callers mask BOS and UNK in place


class CachedPredictor(Predictor):
    def __init__(self, root, frozen, results):
        super().__init__(root, frozen)
        self.stream = StreamingTransformer(self.tf, self.index)
        benefit = json.loads((results / "benefit_router_frozen.json").read_text())
        self.benefit = make_scorer(benefit["model"])
        self.benefit_cutoff = benefit["decision"]["threshold"]
        self.mass_cutoff = json.loads((results / "routing_control_rule.json").read_text())["threshold"]

    def predict(self, method, prefix, state=None):
        if method not in ("mass", "benefit"):
            return super().predict(method, prefix, state)
        lexical, features = self.lexicon.prefix(prefix)
        if method == "mass":
            call = features[3].item() <= self.mass_cutoff
        else:
            call = self.benefit(features).item() >= self.benefit_cutoff
        scores = lexical
        if call:
            alpha = neural_weight(features, self.frozen["gate"]).item()
            logits = self.transformer(prefix)
            logits[:2] = -torch.inf
            scores = mix(lexical, logits.softmax(-1), alpha)
        return [self.vocab[i] for i in scores.topk(3).indices.tolist()], state, call

    def transformer(self, prefix):
        return self.stream.advance(prefix)


def check(predictor, sents):
    """Compare catch-up, truncation, edit resets and sequential predictions."""
    worst = 0.
    for text in sents:
        predictor.stream.reset()
        for n in (0, 1, 4, 17, len(text), min(10, len(text))):
            prefix = text[:n]
            got = predictor.transformer(prefix)
            expected = Predictor.transformer(predictor, prefix)
            worst = max(worst, (got - expected).abs().max().item())
            torch.testing.assert_close(got, expected, rtol=2e-4, atol=1e-4)
    return worst


def check_candidate_traces(model, dev, reference):
    """Validate cached choices separately from the measured timing loops."""
    modes = ("transformer", "fixed", "learned", "cascade", "mass", "benefit")
    report = {m: dict(positions=0, first_choice_differences=0,
                      shortlist_set_differences=0, target_hit_differences=0) for m in modes}
    for lang, sents in dev.items():
        for sid in reference["timed_ids"]:
            sentence = sents[sid]
            ids = [0] + [model.index.get(c, 1) for c in sentence[:-1]]
            logits = model.tf(torch.tensor([ids]))[0]
            logits[:, :2] = -torch.inf
            neural = logits.softmax(-1)
            lexical = torch.empty_like(neural)
            features = torch.empty((len(sentence), 4))
            model.lexicon.sentence(sentence, lexical, features)
            alpha = neural_weight(features, model.frozen["gate"])
            learned = mix(lexical, neural, alpha[:, None])
            scores = {"transformer": neural, "fixed": mix(lexical, neural, model.frozen["fixed_weight"]),
                      "learned": learned, "cascade": torch.where(
                          alpha[:, None] >= model.frozen["threshold"], learned, lexical),
                      "mass": torch.where(features[:, 3:4] <= model.mass_cutoff, learned, lexical),
                      "benefit": torch.where(model.benefit(features)[:, None] >= model.benefit_cutoff,
                                            learned, lexical)}
            for m in modes:
                model.stream.reset()
                expected_ids = scores[m].topk(3, dim=-1).indices.tolist()
                for i, ids_row in enumerate(expected_ids):
                    observed, _, _ = model.predict(m, sentence[:i])
                    expected = [model.vocab[j] for j in ids_row]
                    record = report[m]
                    record["positions"] += 1
                    record["first_choice_differences"] += observed[0] != expected[0]
                    record["shortlist_set_differences"] += set(observed) != set(expected)
                    record["target_hit_differences"] += (sentence[i] in observed) != (sentence[i] in expected)
    return report


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = json.loads((args.results / "hybrid_frozen.json").read_text())
    prior = json.loads((args.results / "replay.json").read_text())
    model = CachedPredictor(args.root, cfg, args.results)
    dev = read_split(args.root, "dev")
    warm = prior["warmup_id"]
    texts = [dev[lang][warm] for lang in dev] + ["cache check " * 47]
    worst = check(model, texts)
    print("Largest test logit deviation", worst, flush=True)
    if args.verify_only:
        return
    for method in METHODS:
        state = None
        model.stream.reset()
        for i in range(min(90, len(dev["en"][warm]))):
            _, state, _ = model.predict(method, dev["en"][warm][:i], state)
    rounds = []
    for repeat in range(3):
        rng = random.Random(23004 + repeat)
        cases = [(lang, i) for lang in dev for i in prior["timed_ids"]]
        rng.shuffle(cases)
        times = {m: [] for m in METHODS}
        hits = dict.fromkeys(METHODS, 0)
        calls = dict.fromkeys(METHODS, 0)
        processed = dict.fromkeys(METHODS, 0)
        for lang, sid in cases:
            sentence = dev[lang][sid]
            order = list(METHODS)
            rng.shuffle(order)
            for m in order:
                model.stream.reset()
                state = None
                for i, target in enumerate(sentence):
                    prefix = sentence[:i]
                    start = time.perf_counter_ns()
                    choices, state, called = model.predict(m, prefix, state)
                    elapsed = time.perf_counter_ns() - start
                    times[m].append(elapsed)
                    hits[m] += target in choices
                    calls[m] += int(called)
                processed[m] += model.stream.processed
        row = {}
        for m in METHODS:
            if m in prior["methods"]:
                ref = prior["methods"][m]
                assert hits[m] == ref["top3_hits"] and calls[m] == ref["calls"] and len(times[m]) == ref["positions"], m
            elif rounds:
                assert hits[m] == rounds[0][m]["hits"] and calls[m] == rounds[0][m]["calls"], m
            row[m] = dict(positions=len(times[m]), hits=hits[m], calls=calls[m],
                          transformer_input_positions=processed[m], total_decoder_ms=sum(times[m])/1e6,
                          mean_ms=sum(times[m]) / len(times[m]) / 1e6, **percentiles(times[m]))
        rounds.append(row)
        print("round", repeat + 1, row["cascade"], flush=True)
    summary = {}
    for m in METHODS:
        summary[m] = {k: median(r[m][k] for r in rounds) for k in rounds[0][m]}
    # On these same target positions a miss adds one grid visit. The measured
    # serial-time crossover is conditional on a constant extra cost per visit.
    extra = rounds[0]["fixed"]["hits"] - rounds[0]["cascade"]["hits"]
    breakpoints = [
        (r["fixed"]["total_decoder_ms"] - r["cascade"]["total_decoder_ms"]) / extra
        for r in rounds
    ] if extra > 0 else []
    parity = check_candidate_traces(model, dev, prior)
    write_json(args.results / "cached_replay.json",
               {"protocol": "M4 Pro, CPU float32, batch one, one intra/inter-op thread, three randomized method-order passes on the same 40 dev sentences. Median of each pass's pooled keystroke p50 and p95. Preallocated exact key/value cache, deferred tokens batch-processed on the next neural call. Non-Transformer implementations as replay.py. No display or input device time.",
                "platform": platform.platform(), "torch": str(torch.__version__),
                "sentence_ids": prior["timed_ids"], "languages": sorted(dev),
                "max_validation_logit_error": worst, "candidate_parity_against_batched_full_prefix": parity,
                "rounds": rounds, "methods": summary,
                "conditional_serial_cost": {"extra_grid_visits_cascade_vs_fixed": extra,
                    "grid_break_even_ms_by_round": breakpoints,
                    "definition": "Same 4279 dev positions in each round. Solve total_decoder_ms + misses * extra_grid_cost_ms for equality. Negative break-even means fixed dominates that pass for every nonnegative grid cost. No observed human interaction times."}})


if __name__ == "__main__":
    main()
