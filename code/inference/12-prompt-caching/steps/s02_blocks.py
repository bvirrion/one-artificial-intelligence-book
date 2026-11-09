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


SYSTEM = tok.encode("You answer questions about the natural sciences. Answer as a textbook "
                    "would: define every term you use, give one worked example, and end with "
                    "a question to think about. The question is:")
store = BlockCache(key)
for q in (" why is the sky blue?", " what is a cell?", " why is the sky blue?"):
    ids = SYSTEM + tok.encode(q)
    cache, found = store.prefill(ids)
    alone = generate_cached(model, torch.tensor([ids]), 12, temperature=0)[0, len(ids):]
    print(f"{q!r:24} {len(ids):4} tokens, {found:3} from the cache; "
          f"reply as computed alone: {reply(cache, ids) == alone.tolist()}")
