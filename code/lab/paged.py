"""Paged KV memory for Book 10 ch. 10: a pool of fixed-size blocks, a block table per sequence, attention through the
table, prefix sharing by reference counts, copy on write, and least-recently-used eviction of unreferenced blocks.

    pool = BlockPool(model.cfg, blocks=64, block_tokens=16)
    seq = Sequence()                                   # an empty block table
    logits = forward_paged(model, ids, seq, pool)       # ids (1, n) at positions seq.length ..; blocks allocated
    twin = pool.fork(seq)                               # the same blocks, each count up by one
    pool.register(seq, hashes)                          # full blocks findable by prefix hash, kept after release
    seq.release(pool)                                   # every reference handed back

Keys and values live in pool.keys and pool.values, (layers, blocks, heads, block_tokens, head_d) float32. A sequence's
token at position i sits in block seq.table[i // block_tokens], row i % block_tokens. A block is in use while its
count is above 0; at 0 it returns to the free list, or, if registered under a prefix hash, to the evictable cache,
from which allocate() takes the least recently used block when the free list is empty. Before writing into a block
whose count is above 1, forward_paged copies it (copy_on_write=False stages the bug of writing in place).
"""
from collections import OrderedDict
from dataclasses import dataclass, field

import torch


@dataclass
class Sequence:
    table: list = field(default_factory=list)
    length: int = 0

    def release(self, pool):
        for b in self.table:
            pool.release(b)
        self.table, self.length = [], 0


class BlockPool:
    def __init__(self, cfg, blocks, block_tokens=16, *, copy_on_write=True):
        shape = (cfg.layers, blocks, cfg.heads, block_tokens, cfg.head_d)
        self.keys, self.values = torch.zeros(shape), torch.zeros(shape)
        self.blocks, self.block_tokens, self.copy_on_write = blocks, block_tokens, copy_on_write
        self.copies = 0  # blocks copied before a write
        self.refs = [0] * blocks
        self.free = list(range(blocks))[::-1]
        self.cached = OrderedDict()  # hash -> block, count 0, least recently used first
        self.hash_of, self.block_of = {}, {}  # registered blocks, both ways

    def bytes(self):
        return self.keys.nbytes + self.values.nbytes

    def in_use(self):
        return sum(r > 0 for r in self.refs)

    def allocate(self):
        if not self.free and self.cached:
            h, b = self.cached.popitem(last=False)
            del self.hash_of[b], self.block_of[h]
            self.free.append(b)
        if not self.free:
            raise MemoryError(f"no free KV block: all {self.blocks} are referenced")
        b = self.free.pop()
        self.refs[b] = 1
        return b

    def share(self, b):
        if self.refs[b] == 0:
            del self.cached[self.hash_of[b]]
        self.refs[b] += 1

    def release(self, b):
        self.refs[b] -= 1
        if self.refs[b] == 0:
            if b in self.hash_of:
                self.cached[self.hash_of[b]] = b
            else:
                self.free.append(b)

    def fork(self, seq):
        for b in seq.table:
            self.share(b)
        return Sequence(list(seq.table), seq.length)

    def register(self, seq, hashes):
        """Make seq's full blocks findable: block i under hashes[i]. A hash already registered keeps its block."""
        for b, h in zip(seq.table[:seq.length // self.block_tokens], hashes, strict=False):
            if h not in self.block_of and b not in self.hash_of:
                self.hash_of[b], self.block_of[h] = h, b

    def lookup(self, hashes):
        """A Sequence holding the longest run of registered blocks that starts the prefix, each count up by one."""
        seq = Sequence()
        for h in hashes:
            if h not in self.block_of:
                break
            self.share(self.block_of[h])
            seq.table.append(self.block_of[h])
        seq.length = len(seq.table) * self.block_tokens
        return seq

    def prepare(self, seq, start, end):
        """Blocks for positions start .. end - 1: new ones at the end, and a copy of each shared one to be written."""
        while len(seq.table) * self.block_tokens < end:
            seq.table.append(self.allocate())
        for i in range(start // self.block_tokens, (end - 1) // self.block_tokens + 1):
            old = seq.table[i]
            if self.copy_on_write and self.refs[old] > 1:
                new = self.allocate()
                self.keys[:, new], self.values[:, new] = self.keys[:, old], self.values[:, old]
                self.release(old)
                seq.table[i] = new
                self.copies += 1


@torch.no_grad()
def forward_paged(model, ids, seq, pool):
    """Logits (1, n, n_v) for ids (1, n) at positions seq.length .. seq.length + n - 1, keys and values in the pool."""
    n, start = ids.shape[1], seq.length
    end, bt = start + n, pool.block_tokens
    if end > model.cfg.block_size:
        raise ValueError(f"{start} cached + {n} new tokens > block size {model.cfg.block_size}")
    pool.prepare(seq, start, end)
    where = torch.arange(start, end)
    table = torch.tensor(seq.table[:(end + bt - 1) // bt])
    blocks, rows = table[where // bt], where % bt
    future = torch.arange(end)[None, :] > where[:, None]  # (n, end)
    x = model.token(ids) + model.position(where)
    for layer, block in enumerate(model.blocks):
        a, h = block.attention, block.norm1(x)
        q = a.split(a.query(h))  # (1, heads, n, head_d)
        pool.keys[layer, blocks, :, rows] = a.key(h).view(n, a.heads, a.head_d)
        pool.values[layer, blocks, :, rows] = a.value(h).view(n, a.heads, a.head_d)
        k = pool.keys[layer, table].transpose(0, 1).reshape(a.heads, -1, a.head_d)[None, :, :end]
        v = pool.values[layer, table].transpose(0, 1).reshape(a.heads, -1, a.head_d)[None, :, :end]
        scores = (q @ k.transpose(-2, -1) / a.head_d**0.5).masked_fill(future, float("-inf"))
        x = x + a.out((scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(1, n, -1))
        x = x + block.feed_forward(block.norm2(x))
    seq.length = end
    return model.head(model.norm(x))


@torch.no_grad()
def generate_paged(model, ids, n, seq, pool, *, banned=tuple(range(512, 528))):
    """Greedy: n new tokens after ids (a list) for seq, prefill first. Returns the new tokens."""
    logits = forward_paged(model, torch.tensor([ids]), seq, pool)[0, -1]
    out = []
    for _ in range(n):
        logits[list(banned)] = float("-inf")
        out.append(int(logits.argmax()))
        if len(out) < n:
            logits = forward_paged(model, torch.tensor([[out[-1]]]), seq, pool)[0, -1]
    return out
