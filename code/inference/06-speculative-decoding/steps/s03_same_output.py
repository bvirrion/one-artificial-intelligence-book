import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.kv import KVCache, forward_cached, generate_cached

target, tok = base_model()
draft, _ = base_model("small")
val = load_corpus("base").val
PROMPTS = [val[i * 40_000: i * 40_000 + 24][None] for i in range(8)]
BANNED = list(range(512, 528))  # the chat ids, which the base model never saw


def greedy(logits):
    logits[..., BANNED] = float("-inf")
    return logits.argmax(dim=-1)


@torch.no_grad()
def speculate(target, draft, ids, n, k):
    """Greedy speculative decoding: ids with n more tokens, and the number of target calls it took."""
    t_cache, d_cache = KVCache(target.cfg), KVCache(draft.cfg)
    out, calls = ids, 0
    while out.shape[1] < ids.shape[1] + n:
        guess, drafted = out[:, d_cache.position:], []
        for _ in range(k):  # the draft: k cheap calls, one token each
            guess = greedy(forward_cached(draft, guess, d_cache)[:, -1:])
            drafted.append(guess.item())
        feed = torch.cat([out[:, t_cache.position:], torch.tensor([drafted])], dim=1)
        checked = greedy(forward_cached(target, feed, t_cache)[0, -k - 1:]).tolist()  # the target: one call
        calls += 1
        m = 0
        while m < k and drafted[m] == checked[m]:
            m += 1
        length = out.shape[1]
        out = torch.cat([out, torch.tensor([drafted[:m] + [checked[m]]])], dim=1)  # m kept, and one of the target's
        t_cache.position = length + m  # forget what was computed for the rejected tokens
        d_cache.position = min(d_cache.position, length + m)
    return out[:, : ids.shape[1] + n], calls


print(" k  same as greedy  tokens per target call")
for k in (1, 2, 4, 6):
    same, calls = 0, 0
    for ids in PROMPTS:
        out, c = speculate(target, draft, ids, 32, k)
        same += torch.equal(out, generate_cached(target, ids, 32, temperature=0))
        calls += c
    print(f"{k:2}  {same}/8 prompts     {32 * 8 / calls:.2f}")
out, _ = speculate(target, draft, PROMPTS[3], 32, 2)
print(tok.decode(PROMPTS[3][0].tolist()), "|", tok.decode(out[0, 24:].tolist()))
