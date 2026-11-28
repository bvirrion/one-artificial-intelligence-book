"""This laptop as chapter 5 measured it, read from that chapter's captured outputs (STREAM's
triad, ten accumulators of fused multiply-adds), and the training steps the chapter times."""
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.gpt import GPT, GPTConfig
from lab.perfmodel import Hardware

CH5 = Path(__file__).resolve().parents[2] / "05-memory-bandwidth-and-arithmetic-intensity"


def laptop(**fields) -> Hardware:
    stream = (CH5 / "outputs" / "s02_stream.txt").read_text()
    peak = (CH5 / "outputs" / "s04_peak.txt").read_text()
    gb_s = float(re.search(r"triad .* ([\d.]+) GB/s", stream).group(1))
    gflop_s = float(re.search(r"10 accumulator\(s\) +([\d.]+) GFLOP/s", peak).group(1))
    return Hardware("laptop core", gflop_s * 1e9, gb_s * 1e9, **fields)


def shape(d, heads, layers, B, T):  # a GPT of chapter 1's vocabulary, and its batch
    return GPTConfig(528, d, heads, layers, T), B, T


def trainer(cfg, B, T):
    """One AdamW training step of lab.gpt on random tokens, on one thread."""
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = torch.randint(0, cfg.vocab_size, (2, B, T))

    def step():
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return step
