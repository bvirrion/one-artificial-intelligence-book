import hashlib
import random
import time

import torch
from lab.base_model import base_model
from lab.kv import KVCache, forward_cached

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


NOTE = ("Notes for project {}: the budget review moved to Thursday, the supplier asked "
        "for a longer contract, and the team wants two more weeks for testing.")
CANDIDATES = [tok.encode(NOTE.format(n))[:64] for n in ("Alder", "Birch", "Cedar", "Damson")]


def ttft(cache, ids):
    start = time.perf_counter()
    cache.prefill(ids)
    return time.perf_counter() - start


def attack(salted, trials=20):
    """The victim sends one note; the attacker times one request per candidate and guesses
    the fastest. Both tenants' caches share one store."""
    right, rng = 0, random.Random(5)
    for _ in range(trials):
        store, victim = {}, rng.randrange(len(CANDIDATES))
        cache = {}
        for t in "VA":  # the victim and the attacker, with the tenant's name as the salt
            cache[t] = BlockCache(lambda ids, i, t=t: key(ids, i, t if salted else ""))
            cache[t].store = store
        cache["V"].prefill(CANDIDATES[victim] + tok.encode(" Summarise."))
        times = [ttft(cache["A"], c + tok.encode(" Hello.")) for c in CANDIDATES]
        right += times.index(min(times)) == victim
    return right, times


for salted in (False, True):
    right, times = attack(salted)
    last = " ".join(f"{1000 * t:.2f}" for t in times)
    print(f"salted per tenant: {salted!s:5}  right guesses: {right} of 20  "
          f"last trial, ms: {last}")
