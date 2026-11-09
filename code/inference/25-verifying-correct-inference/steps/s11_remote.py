"""A server returns tokens and a proof, the top 8 features every 16th position: a check."""
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.kv import SPECIALS, KVCache, forward_cached
from lab.quant import quantised_copy

model, tok = base_model()
val = load_corpus("base").val
PROMPTS = [val[i * 60_000: i * 60_000 + 16][None] for i in range(4)]
EVERY, K, TOL = 16, 8, 1e-4


def serve(weights, ids, half=False, temperature=1.0, n=64, seed=5):
    """Sample n tokens with a cache; the proof: the top K final features, as they pass."""
    seen, g, cache = [], torch.Generator().manual_seed(seed), KVCache(weights.cfg)
    hook = weights.norm.register_forward_hook(lambda module, args, out: seen.append(out[0]))
    logits, out = forward_cached(weights, ids, cache)[0, -1], ids
    for _ in range(n):
        if half:  # a cheaper cache: every stored key and value rounded to float16
            cache.keys[:], cache.values[:] = cache.keys.half(), cache.values.half()
        logits[list(SPECIALS)] = float("-inf")
        token = torch.multinomial((logits / temperature).softmax(-1), 1, generator=g)
        out = torch.cat([out, token[None]], dim=1)
        logits = forward_cached(weights, token[None], cache)[0, -1]
    hook.remove()
    return out, torch.cat(seen)[EVERY - 1::EVERY].topk(K, dim=-1)  # positions 15, 31, ...


def check(ids, proof):
    """The verifier: one forward over the whole text; the same top K, values within TOL."""
    with torch.no_grad():
        top = model.features(ids)[0, EVERY - 1::EVERY].topk(K, dim=-1)
    same = bool((top.indices == proof.indices).all())
    return same, (top.values - proof.values).abs().max().item()


print("server                       indices equal  largest difference  accepted")
SERVERS = {"honest, cached": (model, False, 1.0),
           "keys and values in float16": (model, True, 1.0),
           "weights rounded to 8 bits": (quantised_copy(model, 8, axis=0), False, 1.0),
           "samples at temperature 0.5": (model, False, 0.5)}
for name, (weights, half, temperature) in SERVERS.items():
    results = [check(*serve(weights, ids, half, temperature)) for ids in PROMPTS]
    same, diff = all(r[0] for r in results), max(r[1] for r in results)
    print(f"{name:28} {same!s:>13}  {diff:18.1e}  {same and diff <= TOL!s:>8}")
