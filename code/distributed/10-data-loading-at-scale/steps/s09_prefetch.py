import queue
import tempfile
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from lab.corpus import load_text
from lab.data import load_sample
from lab.model import TinyGPT
from lab.shards import write_shards

T, SHARD_TOKENS, BATCH, STEPS, WIDTH = 32, 8192, 8, 400, 32
tok, _ = load_sample()
paragraphs = [p for p in load_text("sample").split("\n\n") if p.strip()]
docs = [("sample", f"p{i:04d}", p) for i, p in enumerate(paragraphs[: int(0.9 * len(paragraphs))])]


def batch_of(manifest, refs):
    """Read and stack the windows of one batch."""
    rows = []
    for shard, offset in refs:
        data = np.memmap(manifest.root / manifest.shards[shard].file, dtype=np.uint16, mode="r")
        rows.append(data[offset : offset + T + 1].astype(np.int64))
    return torch.from_numpy(np.stack(rows))


def slow_tier(rng):
    """The time to fetch one batch: 1 ms, and one batch in ten waits 20 ms more, as storage does now and then."""
    time.sleep(0.001 + (0.020 if rng.random() < 0.1 else 0.0))


def reader(manifest, refs, out, stop):
    """A loader thread: fetch batches in order and put them on the queue, waiting while it is full, until `stop`."""
    rng = np.random.default_rng(0)
    for i in range(0, len(refs) - BATCH + 1, BATCH):
        slow_tier(rng)
        batch = batch_of(manifest, refs[i : i + BATCH])
        while not stop.is_set():
            try:
                out.put(batch, timeout=0.05)
                break
            except queue.Full:
                pass
        if stop.is_set():
            return


def train(manifest, refs, depth):
    """STEPS steps fed by a queue of `depth` batches (0: fetch in the training loop); wait and work per step."""
    stop, threads = threading.Event(), []
    if depth:
        batches = queue.Queue(maxsize=depth)
        threads = [threading.Thread(target=reader, args=(manifest, refs, batches, stop))]
        threads[0].start()
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=T)
    opt = torch.optim.SGD(model.parameters(), lr=0.5, momentum=0.9)
    wait = work = 0.0
    for step in range(STEPS):
        start = time.perf_counter()
        if depth:
            w = batches.get()
        else:
            slow_tier(rng)
            w = batch_of(manifest, refs[step * BATCH : (step + 1) * BATCH])
        ready = time.perf_counter()
        loss = F.cross_entropy(model(w[:, :-1]).flatten(0, 1), w[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        wait, work = wait + ready - start, work + time.perf_counter() - ready
    stop.set()
    for t in threads:
        t.join()
    return wait / STEPS, work / STEPS


with tempfile.TemporaryDirectory() as tmp:
    manifest = write_shards(docs, tmp, SHARD_TOKENS, tok)
    refs = [(i, o) for i, s in enumerate(manifest.shards) for o in range(0, s.tokens - T, T)]
    order = [refs[i] for i in np.random.default_rng(0).permutation(len(refs))]
    print("queue depth   ms waiting per step   ms training per step   stall   batches held, bytes")
    for depth in (0, 1, 2, 4, 8, 16):
        wait, work = train(manifest, order, depth)
        held = depth * BATCH * (T + 1) * 8  # int64 tokens
        print(f"{depth:11d}   {1000 * wait:19.2f}   {1000 * work:20.2f}   {wait / (wait + work):5.0%}   {held:19,d}")
