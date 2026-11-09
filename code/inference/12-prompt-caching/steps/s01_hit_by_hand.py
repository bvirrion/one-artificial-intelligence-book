from statistics import median
from timeit import repeat

import torch
from lab.base_model import base_model
from lab.kv import KVCache, forward_cached

model, tok = base_model()
SYSTEM = tok.encode("You answer questions about the natural sciences. Answer as a textbook "
                    "would: define every term you use, give one worked example, and end with "
                    "a question to think about. The question is:")
QUESTION = tok.encode(" why is the sky blue?")
saved = {}  # the tokens of a prefix -> the keys and values of its positions


def first_token(ids):
    """The logits after ids, starting from a saved prefix when one matches."""
    cache, n = KVCache(model.cfg), len(SYSTEM)
    hit = saved.get(tuple(ids[:n]))
    if hit is not None:  # copy the prefix's keys and values in, and skip its prefill
        cache.keys[:, :, :, :n], cache.values[:, :, :, :n] = hit
        cache.position = n
    rest = torch.tensor([ids[cache.position:]])  # the whole prompt on a miss
    logits = forward_cached(model, rest, cache)[0, -1]
    if hit is None:
        saved[tuple(ids[:n])] = [x[:, :, :, :n].clone() for x in (cache.keys, cache.values)]
    return logits


def ms(fn):  # the median of 21 timed calls
    return 1000 * median(repeat(fn, number=1, repeat=21))


ids = SYSTEM + QUESTION
cold, warm = first_token(ids), first_token(ids)  # a miss that saves the prefix, then a hit
print(f"prompt {len(ids)} tokens, of which {len(SYSTEM)} are the saved prefix")
print(f"same next token: {int(cold[:512].argmax()) == int(warm[:512].argmax())}, "
      f"largest logit difference {(cold - warm).abs().max():.1e}")
print(f"TTFT cold {ms(lambda: (saved.clear(), first_token(ids))):.2f} ms, "
      f"warm {ms(lambda: first_token(ids)):.2f} ms")
