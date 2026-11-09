"""Chapter 2's two computed charts: KV bytes against concurrent requests, and the cached path's largest logit
difference from the full pass at each position, right and off by one (BASE, one validation window)."""
from pathlib import Path

import torch
from lab.base_model import BASE, base_model
from lab.corpus import load_corpus
from lab.kv import KVCache, attend

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

per_token = 2 * BASE.layers * BASE.d * 4
with (OUT / "kv_bytes.csv").open("w") as f:
    f.write("requests,T128,T1024,T8192\n")
    for B in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        f.write(f"{B},{B * 128 * per_token / 2**20:.4f},{B * 1024 * per_token / 2**20:.4f},"
                f"{B * 8192 * per_token / 2**20:.4f}\n")

model, _ = base_model()
w = load_corpus("base").val[:128][None]
with torch.no_grad():
    full = model(w)[0]


def per_position(shift):
    """lab.kv's cached step, one token at a time, with the position shifted back by `shift`."""
    cache, rows = KVCache(model.cfg), []
    for t in range(128):
        pos = max(t - shift, 0)
        x = model.token(w[:, t:t + 1]) + model.position(torch.tensor([pos]))
        with torch.no_grad():
            for layer, block in enumerate(model.blocks):
                x = x + attend(block.attention, block.norm1(x), cache, layer)
                x = x + block.feed_forward(block.norm2(x))
            logits = model.head(model.norm(x))[0, 0]
        cache.position += 1
        rows.append((logits - full[t]).abs().max().item())
    return rows


right, off = per_position(0), per_position(1)
with (OUT / "parity.csv").open("w") as f:
    f.write("position,right,off_by_one\n")
    for t in range(128):
        f.write(f"{t},{max(right[t], 1e-9):.3e},{max(off[t], 1e-9):.3e}\n")
