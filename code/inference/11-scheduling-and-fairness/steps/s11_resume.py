import torch
from lab.base_model import base_model
from lab.kv import SPECIALS, KVCache, forward_cached
from lab.sampling import filter_logits

model, _ = base_model()
PROMPT = torch.tensor([[100 + (7 * i) % 300 for i in range(24)]])
SENT = 20  # tokens streamed to the client before the request is preempted


def stream(ids, n, g):
    """n tokens sampled at temperature 0.8 after ids, from a fresh cache: a prefill, then steps."""
    cache, out = KVCache(model.cfg), []
    logits = forward_cached(model, ids, cache)[:, -1]
    for _ in range(n):
        logits[:, list(SPECIALS)] = float("-inf")
        token = torch.multinomial(filter_logits(logits, 0.8).softmax(dim=-1), 1, generator=g)
        out.append(int(token))
        logits = forward_cached(model, token, cache)[:, -1]
    return out


def seed(s):
    return torch.Generator().manual_seed(s)


whole = stream(PROMPT, 40, seed(7))  # the request as it runs if nobody preempts it
g = seed(7)
sent = stream(PROMPT, SENT, g)  # what the client has received
state = g.get_state()  # the generator, saved with the request

again = stream(PROMPT, 40, seed(8))  # recomputed from the prompt, with a new seed
differ = sum(a != b for a, b in zip(again[:SENT], sent, strict=True))
print(f"restart from the prompt: {differ} of the {SENT} tokens sent differ")
resumed = torch.tensor([PROMPT[0].tolist() + sent])  # the prompt and every token sent
ok = stream(resumed, 20, seed(8)) == whole[SENT:]  # a new seed
print(f"recompute prompt + {SENT} sent, new seed: the next 20 equal the run never preempted: {ok}")
g.set_state(state)
ok = stream(resumed, 20, g) == whole[SENT:]
print(f"recompute prompt + {SENT} sent, saved generator: the next 20 equal it: {ok}")
