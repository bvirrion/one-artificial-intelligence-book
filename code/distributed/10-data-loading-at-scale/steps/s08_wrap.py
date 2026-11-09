import hashlib
import itertools
import multiprocessing as mp
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F
from lab.collectives import all_reduce, connect_mesh
from lab.corpus import load_text
from lab.data import load_sample
from lab.ddp import PeerLost
from lab.model import TinyGPT
from lab.shards import write_shards
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

T, SHARD_TOKENS, BATCH, WIDTH, WORLD, PORT, STEPS = 32, 8192, 8, 32, 4, 29684, 600
tok, _ = load_sample()
paragraphs = [p for p in load_text("sample").split("\n\n") if p.strip()]
cut = int(0.9 * len(paragraphs))  # the last tenth is held out for validation
docs = [("sample", f"p{i:04d}", p) for i, p in enumerate(paragraphs[:cut])]


def windows_of(manifest):
    """Every window of T + 1 tokens as (shard, offset); a shard's tail shorter than a window is dropped."""
    return [(i, o) for i, s in enumerate(manifest.shards) for o in range(0, s.tokens - T, T)]


def read(manifest, ref, latency=0.0):
    """The tokens of one window, read from its shard file; `latency` seconds stand for a slower storage tier."""
    time.sleep(latency)
    shard, offset = ref
    data = np.memmap(manifest.root / manifest.shards[shard].file, dtype=np.uint16, mode="r")
    return data[offset : offset + T + 1].astype(np.int64)


class Stream(IterableDataset):
    """The windows of `refs` in order, from the shards of this rank's loader process only, epoch after epoch."""

    def __init__(self, manifest, refs, rank=0, world=1):
        self.manifest, self.refs, self.rank, self.world = manifest, refs, rank, world

    def __iter__(self):
        info = get_worker_info()  # None in the training process itself
        workers, worker = (info.num_workers, info.id) if info else (1, 0)
        reader, readers = self.rank * workers + worker, self.world * workers
        for _epoch in itertools.count():  # never runs out: the trainer decides when to stop
            for i, ref in enumerate(self.refs):
                if ref[0] % readers == reader:  # shard j belongs to reader j mod (ranks x loader processes)
                    yield i, torch.from_numpy(read(self.manifest, ref))


def rank_main(rank, manifest, order, queue):
    """One data-parallel rank: its own shards, one loader process (itself), for STEPS steps agreed in advance."""
    group = connect_mesh(rank, WORLD, PORT, timeout=2)  # a short timeout, so that the hang ends
    torch.manual_seed(0)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=T)
    opt = torch.optim.SGD(model.parameters(), lr=0.5, momentum=0.9)
    params, ids = list(model.parameters()), []
    try:
        for steps, (i, w) in enumerate(DataLoader(Stream(manifest, order, rank, WORLD), batch_size=BATCH)):
            if steps == STEPS:
                break
            ids += i.tolist()
            loss = F.cross_entropy(model(w[:, :-1]).flatten(0, 1), w[:, 1:].flatten())
            opt.zero_grad()
            loss.backward()
            mean = all_reduce(group, torch.cat([p.grad.reshape(-1) for p in params]))
            for p, g in zip(params, torch.split(mean, [p.numel() for p in params]), strict=True):
                p.grad.copy_(g.view_as(p))
            opt.step()
        own = len(set(ids))  # this rank's windows: an epoch is one pass over them
        once = all(len(set(ids[k : k + own])) == len(ids[k : k + own]) for k in range(0, len(ids), own))
        weights = hashlib.sha256(torch.cat([p.detach().reshape(-1) for p in params]).numpy().tobytes()).hexdigest()
        queue.put((rank, f"rank {rank}: {STEPS} steps, {len(ids) / own:.2f} epochs of its {own:,} windows, "
                         f"each window once per epoch: {once}; weights {weights[:12]}"))
    except PeerLost:
        queue.put((rank, f"rank {rank}: lost a peer at step {steps + 1}"))


with tempfile.TemporaryDirectory() as tmp:
    manifest = write_shards(docs, tmp, SHARD_TOKENS, tok)
    refs = windows_of(manifest)
    order = [refs[i] for i in np.random.default_rng(0).permutation(len(refs))]
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=rank_main, args=(r, manifest, order, queue)) for r in range(WORLD)]
    for p in procs:
        p.start()
    for _, line in sorted(queue.get(timeout=120) for _ in procs):
        print(line)
    for p in procs:
        p.join()
