import copy

import torch
from lab.base_model import base_model
from lab.ddp import digest
from lab.kv import KVCache, forward_cached, generate_cached
from lab.quant import quantised_copy

model, tok = base_model()
SYSTEM = tok.encode("You answer questions about the natural sciences. Answer as a textbook "
                    "would: define every term you use, give one worked example, and end with "
                    "a question to think about. The question is:")
QUESTION = tok.encode(" why is the sky blue?")
tier = {}  # the slow tier: prefix tokens -> (digest of the model that wrote it, its cache)


def save(model, ids):
    cache = KVCache(model.cfg)
    forward_cached(model, torch.tensor([ids]), cache)
    tier[tuple(ids)] = (digest(model), cache)


def restore(model, ids, check=True):
    written_by, cache = tier[tuple(ids)]
    if check and written_by != digest(model):
        raise ValueError(f"KV written by model {written_by}, not by {digest(model)}: "
                         "recompute the prefix")
    return copy.deepcopy(cache)


def reply(model, cache, n=12):
    out, logits = [], forward_cached(model, torch.tensor([QUESTION]), cache)[0, -1]
    for _ in range(n):
        out.append(int(logits[:512].argmax()))
        logits = forward_cached(model, torch.tensor([out[-1:]]), cache)[0, -1]
    return tok.decode(out)


save(model, SYSTEM)  # written by yesterday's deployment
new = quantised_copy(model, 4)  # today's: a 4-bit build of the same model, chapter 3's
alone = generate_cached(new, torch.tensor([SYSTEM + QUESTION]), 12, temperature=0)
print(f"today's model alone:   {tok.decode(alone[0, len(SYSTEM + QUESTION):].tolist())!r}")
print(f"on yesterday's prefix: {reply(new, restore(new, SYSTEM, check=False))!r}")
reply(new, restore(new, SYSTEM))
