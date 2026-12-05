"""Train a character-level Transformer or LSTM from scratch and evaluate top-3 error.

Usage:
  python train_char_model.py --arch transformer --minutes 30   -> results/transformer.json
  python train_char_model.py --arch lstm --minutes 30          -> results/lstm.json
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(dropout))
        self.heads, self.dropout = heads, dropout

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=2)
        q, k, v = (t.view(B, T, self.heads, D // self.heads).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class CharTransformer(nn.Module):
    def __init__(self, vocab, d, layers, heads, block, dropout):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(block, d)
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(layers))
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        self.apply(self._init_weights)      # small init as in nanoGPT; the default N(0, 1) embedding gives huge logits

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))


class CharLSTM(nn.Module):
    def __init__(self, vocab, d, layers, dropout):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.lstm = nn.LSTM(d, d, layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(d, vocab)

    def forward(self, idx):
        return self.head(self.lstm(self.tok(idx))[0])


@torch.no_grad()
def evaluate(model, args, stoi, unk, device, split):
    model.eval()
    fdir = os.path.join(args.data_dir, "flores", split)
    res = {}
    for fn in sorted(os.listdir(fdir)):
        sents = open(os.path.join(fdir, fn), encoding="utf-8").read().splitlines()
        n = top1 = top3 = 0
        for i in range(0, len(sents), 64):
            seqs = [[stoi["\n"]] + [stoi.get(ch, unk) for ch in s] for s in sents[i:i + 64]]
            seqs = [s[:args.block + 1] for s in seqs]
            L = max(len(s) for s in seqs)
            x = torch.full((len(seqs), L - 1), stoi["\n"], dtype=torch.long)
            y = torch.full((len(seqs), L - 1), -1, dtype=torch.long)
            for j, s in enumerate(seqs):
                x[j, :len(s) - 1] = torch.tensor(s[:-1])
                y[j, :len(s) - 1] = torch.tensor(s[1:])
            x, y = x.to(device), y.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(x).float()
            logits[..., unk] = -1e9                  # never show the unknown symbol
            logits[..., stoi["\n"]] = -1e9          # or the sentence separator
            pred = logits.topk(3, dim=-1).indices
            mask = y >= 0
            ok = y != unk                            # an out-of-vocabulary target is always a miss
            n += mask.sum().item()
            top1 += ((pred[..., 0] == y) & mask & ok).sum().item()
            top3 += ((pred == y.unsqueeze(-1)).any(-1) & mask & ok).sum().item()
        res[fn[:-4]] = {"n": n, "top1_err": 1 - top1 / n, "top3_err": 1 - top3 / n}
    model.train()
    return res


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def latency_ms(model, device, prefix_len=100, runs=200):
    model.eval()
    x = torch.randint(2, 50, (1, prefix_len), device=device)
    for _ in range(20):
        model(x)
    sync(device)
    t = time.perf_counter()
    for _ in range(runs):
        model(x)[:, -1].topk(3)
    sync(device)
    model.train()
    return 1000 * (time.perf_counter() - t) / runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["transformer", "lstm"], default="transformer")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--max_steps", type=int, default=20000)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")   # Apple-silicon GPU
    else:
        device = torch.device("cpu")

    vocab = json.load(open(os.path.join(args.data_dir, "vocab.json"), encoding="utf-8"))
    stoi = {ch: i for i, ch in enumerate(vocab)}
    unk = stoi["�"]
    text = open(os.path.join(args.data_dir, "train.txt"), encoding="utf-8").read()
    data = torch.tensor([stoi.get(ch, unk) for ch in text], dtype=torch.long)
    print(f"train chars: {len(data):,}  vocab: {len(vocab)}  device: {device}")

    if args.arch == "transformer":
        model = CharTransformer(len(vocab), args.d, args.layers, args.heads, args.block, args.dropout)
    else:
        model = CharLSTM(len(vocab), args.d * 2, 2, args.dropout)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.arch}: {n_params / 1e6:.2f}M parameters")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    warmup, log, t0, step = 200, [], time.time(), 0
    while step < args.max_steps and time.time() - t0 < 60 * args.minutes:
        frac = min(1.0, (time.time() - t0) / (60 * args.minutes))   # cosine schedule over the time budget
        lr = args.lr * min(1.0, (step + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        ix = torch.randint(len(data) - args.block - 1, (args.batch,))
        x = torch.stack([data[i:i + args.block] for i in ix]).to(device)
        y = torch.stack([data[i + 1:i + args.block + 1] for i in ix]).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = F.cross_entropy(model(x).float().view(-1, len(vocab)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0:
            log.append({"step": step, "minutes": (time.time() - t0) / 60, "train_loss": loss.item()})
            print(log[-1])
        step += 1

    langs = evaluate(model, args, stoi, unk, device, "dev")
    res = {
        "method": args.arch, "params_M": n_params / 1e6, "steps": step,
        "train_minutes": (time.time() - t0) / 60, "final_train_loss": log[-1]["train_loss"],
        "split": "dev", "languages": langs,
        "macro_top3_err": sum(v["top3_err"] for v in langs.values()) / len(langs),
        "macro_top1_err": sum(v["top1_err"] for v in langs.values()) / len(langs),
        "latency_ms_per_step": latency_ms(model, device),
        "device": (torch.cuda.get_device_name(0) if device.type == "cuda"
                   else "Apple GPU (MPS)" if device.type == "mps" else "cpu"),
        "args": vars(args), "log": log,
    }
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(f"results/{args.arch}.json", "w"), indent=2)
    torch.save(model.state_dict(), f"results/{args.arch}.pt")
    print(json.dumps({k: v for k, v in res.items() if k not in ("languages", "log", "args")}, indent=2))


if __name__ == "__main__":
    main()
