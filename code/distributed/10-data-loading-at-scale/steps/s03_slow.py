import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F
from lab.corpus import load_text
from lab.data import load_sample
from lab.model import TinyGPT
from lab.shards import write_shards
from lab.trainer import evaluate

T, SHARD_TOKENS, BATCH, STEPS, WIDTH, LATENCY = 32, 8192, 8, 200, 32, 0.005
tok, _ = load_sample()
paragraphs = [p for p in load_text("sample").split("\n\n") if p.strip()]
cut = int(0.9 * len(paragraphs))  # the last tenth is held out for validation
docs = [("sample", f"p{i:04d}", p) for i, p in enumerate(paragraphs[:cut])]
val_data = torch.tensor(tok.encode("\n\n".join(paragraphs[cut:])))


def windows_of(manifest):
    """Every window of T + 1 tokens as (shard, offset); a shard's tail shorter than a window is dropped."""
    return [(i, o) for i, s in enumerate(manifest.shards) for o in range(0, s.tokens - T, T)]


def read(manifest, ref, latency=0.0):
    """The tokens of one window, read from its shard file; `latency` seconds stand for a slower storage tier."""
    time.sleep(latency)
    shard, offset = ref
    data = np.memmap(manifest.root / manifest.shards[shard].file, dtype=np.uint16, mode="r")
    return data[offset : offset + T + 1].astype(np.int64)


def batches(manifest, refs, latency=0.0):
    """The input pipeline: windows in the order of `refs`, read and stacked into batches of BATCH."""
    for i in range(0, len(refs) - BATCH + 1, BATCH):
        w = torch.from_numpy(np.stack([read(manifest, r, latency) for r in refs[i : i + BATCH]]))
        yield w[:, :-1], w[:, 1:]


def train(loader):
    """STEPS steps of SGD; the mean time per step spent waiting for the loader and spent training, from step 6."""
    torch.manual_seed(0)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=T)
    opt = torch.optim.SGD(model.parameters(), lr=0.5, momentum=0.9)
    waits, works, it = [], [], iter(loader)
    for _ in range(STEPS):
        start = time.perf_counter()
        x, y = next(it)
        ready = time.perf_counter()
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        waits.append(ready - start)
        works.append(time.perf_counter() - ready)
    wait, work = sum(waits[5:]) / (STEPS - 5), sum(works[5:]) / (STEPS - 5)
    return evaluate(model, val_data, T)[0], wait, work


def report(name, val, wait, work):
    print(f"{name}: waiting {1000 * wait:5.1f} ms, training {1000 * work:4.1f} ms per step, "
          f"stall {wait / (wait + work):4.0%}; validation loss {val:.3f}")


with tempfile.TemporaryDirectory() as tmp:
    manifest = write_shards(docs, tmp, SHARD_TOKENS, tok)
    refs = windows_of(manifest)
    order = [refs[i] for i in np.random.default_rng(0).permutation(len(refs))]
    fast, slow = train(batches(manifest, order)), train(batches(manifest, order, LATENCY))
    report("local shards       ", *fast)
    report(f"{1000 * LATENCY:.0f} ms per window read", *slow)
    print(f"same validation loss to the last bit: {fast[0] == slow[0]}")
