import hashlib

import torch
from lab.base_model import base_model
from lab.kv import KVCache, forward_cached, generate_cached

model, tok = base_model()
BT = 16  # tokens per block


def key(ids, i):
    """Block i's key: its place in the prompt and its own 16 tokens."""
    return hashlib.sha256(repr((i, ids[i * BT:(i + 1) * BT])).encode()).hexdigest()[:16]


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


FIRST = tok.encode("Read the passage below and answer the question after it in one "
                   "sentence, as plainly as you can.")[:32]
SECOND = tok.encode("Here is a passage from an old book. Say what it means, then whether "
                    "the author was right.")[:32]
PASSAGE = tok.encode(" The river rose through the night, and by morning the low fields "
                     "were under water as far as the hills.")[:32]
store = BlockCache(key)
for name, head in (("first", FIRST), ("second", SECOND)):
    ids = head + PASSAGE + tok.encode(" What happened?")
    cache, found = store.prefill(ids)
    alone = generate_cached(model, torch.tensor([ids]), 12, temperature=0)[0, len(ids):]
    out = reply(cache, ids)
    same = out == alone.tolist()
    print(f"{name:7} {found:3} tokens from the cache; same reply as alone: {same}")
    print(f"        {tok.decode(out)!r} against {tok.decode(alone.tolist())!r}")

true = KVCache(model.cfg)
forward_cached(model, torch.tensor([SECOND + PASSAGE]), true)
stored = store.store[key(SECOND + PASSAGE, 2)][0]  # saved after FIRST
for layer in range(model.cfg.layers):
    gap = (stored[layer] - true.keys[layer, :, :, 32:48]).abs().max()
    print(f"layer {layer}: largest difference in the passage's keys {gap:.3f}")
