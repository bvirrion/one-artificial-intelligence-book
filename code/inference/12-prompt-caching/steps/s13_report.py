import hashlib
import time
from collections import OrderedDict

import numpy as np
import torch
from lab.base_model import base_model
from lab.kv import KVCache, forward_cached
from lab.trace import chat_trace, prompt_tokens

model, tok = base_model()
BT = 16  # tokens per block


def key(ids, i, start=""):
    """Block i's key: the hash of block i - 1's key and block i's tokens, so that it stands
    for every token up to the end of block i. start seeds the chain (empty for now)."""
    h = start
    for j in range(i + 1):
        h = hashlib.sha256((h + repr(ids[j * BT:(j + 1) * BT])).encode()).hexdigest()[:16]
    return h


class BlockCache:
    def __init__(self, key):
        self.key, self.store = key, {}  # key -> the block's keys and values

    def prefill(self, ids):
        """A cache holding ids but the last token, each full block copied in if stored."""
        cache, found = KVCache(model.cfg), 0
        for i in range((len(ids) - 1) // BT):  # the last token is always computed
            k, span = self.key(ids, i), slice(i * BT, (i + 1) * BT)
            if k in self.store:
                cache.keys[:, :, :, span], cache.values[:, :, :, span] = self.store[k]
                cache.position, found = cache.position + BT, found + BT
            else:
                forward_cached(model, torch.tensor([ids[span]]), cache)
                self.store[k] = [x[:, :, :, span].clone() for x in (cache.keys, cache.values)]
        if cache.position < len(ids) - 1:  # the tail, unless the blocks end at the last token
            forward_cached(model, torch.tensor([ids[cache.position:-1]]), cache)
        return cache, found


def reply(cache, ids, n=12):
    """n greedy tokens after the prefilled cache; ids[-1] is the token still to feed."""
    out, last = [], ids[-1]
    for _ in range(n):
        last = int(forward_cached(model, torch.tensor([[last]]), cache)[0, -1, :512].argmax())
        out.append(last)
    return out


class Fast(BlockCache):
    """The leading run of stored blocks copied in, the rest of the prompt in one forward,
    and at most capacity blocks kept, the least recently used evicted first."""

    def __init__(self, key, capacity):
        super().__init__(key)
        self.store, self.capacity = OrderedDict(), capacity

    def prefill(self, ids):
        full = (len(ids) - 2) // BT  # full blocks, leaving at least one token to compute
        cache, keys = KVCache(model.cfg), [self.key(ids, i) for i in range(full)]
        run = next((i for i, k in enumerate(keys) if k not in self.store), full)
        for i in range(run):
            span = slice(i * BT, (i + 1) * BT)
            cache.keys[:, :, :, span], cache.values[:, :, :, span] = self.store[keys[i]]
        cache.position = run * BT
        forward_cached(model, torch.tensor([ids[run * BT:-1]]), cache)
        for i in range(run, full):
            span = slice(i * BT, (i + 1) * BT)
            self.store[keys[i]] = [cache.keys[:, :, :, span].clone(),
                                   cache.values[:, :, :, span].clone()]
        for k in reversed(keys):  # the head touched last, evicted last
            self.store.move_to_end(k)
        while len(self.store) > self.capacity:
            self.store.popitem(last=False)
        return cache, run * BT


def one_pass(ids):  # no cache: the prompt in a single forward
    forward_cached(model, torch.tensor([ids[:-1]]), KVCache(model.cfg))
    return None, 0


trace = chat_trace(600, 1.0, block=128)  # generated: 10 minutes of chat, at BASE's block
prompts = [prompt_tokens(r) for r in trace]
print(f"{len(trace)} requests, one at a time; time to fill the cache before the first token")
print("cache                         prompt tokens found   mean (ms)   p90 (ms)")
CACHES = {"none, one forward": one_pass, "every block, one at a time": BlockCache(key).prefill}
CACHES.update((f"leading run, {c} blocks", Fast(key, c).prefill) for c in (16, 64, 256))
CACHES["leading run, unlimited"] = Fast(key, float("inf")).prefill
for name, prefill in CACHES.items():
    times, found = [], 0
    for ids in prompts:
        start = time.perf_counter()
        found += prefill(ids)[1]
        times.append(1000 * (time.perf_counter() - start))
    share = found / sum(len(ids) for ids in prompts)
    p90 = np.percentile(times, 90)
    print(f"{name:29} {share:19.1%} {np.mean(times):11.2f} {p90:10.2f}")
