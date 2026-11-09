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
from torch.utils.data import DataLoader, Dataset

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


class Windows(Dataset):
    """The same windows as a map-style dataset: the DataLoader asks for item i, from whichever process it chooses."""

    def __init__(self, manifest, refs, latency):
        self.manifest, self.refs, self.latency = manifest, refs, latency

    def __len__(self):
        return len(self.refs)

    def __getitem__(self, i):
        return torch.from_numpy(read(self.manifest, self.refs[i], self.latency))


def loader(manifest, refs, workers):
    """A DataLoader with `workers` loader processes (0: read in the training process), batches cut into x and y."""
    for w in DataLoader(Windows(manifest, refs, LATENCY), batch_size=BATCH, num_workers=workers):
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
    for workers in (0, 1, 3):  # 3: with the training process, the four processes the laptop allows
        report(f"loader processes: {workers}", *train(loader(manifest, order, workers)))
