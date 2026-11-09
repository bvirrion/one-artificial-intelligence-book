import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.corpus import load_corpus

model, tok = base_model()
val = load_corpus("base").val
SPECIALS = slice(512, None)


@torch.no_grad()
def step(model, ids, cache):
    """Logits for ids (1, n) placed after the cached positions. cache is a list of (keys, values), one per block."""
    start = cache[0][0].shape[2] if cache else 0
    x = model.token(ids) + model.position(torch.arange(start - 1, start - 1 + ids.shape[1]).clamp(min=0))
    for b, block in enumerate(model.blocks):
        a, h = block.attention, block.norm1(x)
        q, k, v = a.split(a.query(h)), a.split(a.key(h)), a.split(a.value(h))
        if b < len(cache):
            k, v = torch.cat([cache[b][0], k], dim=2), torch.cat([cache[b][1], v], dim=2)
            cache[b] = (k, v)
        else:
            cache.append((k, v))
        end = k.shape[2]
        scores = (q @ k.transpose(-2, -1) / a.head_d**0.5).masked_fill(a.future[start:end, :end], float("-inf"))
        x = x + a.out((scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(x.shape))
        x = x + block.feed_forward(block.norm2(x))
    return model.head(model.norm(x))


def greedy(model, ids, n):
    cache = []
    logits = step(model, ids, cache)[0, -1]
    out = []
    for _ in range(n):
        logits[SPECIALS] = float("-inf")
        out.append(logits.argmax().item())
        logits = step(model, torch.tensor([[out[-1]]]), cache)[0, -1]
    return out


def cached_logits(model, ids, prompt=16):
    """Prefill the first `prompt` tokens, then feed the rest one at a time: the logits at every position."""
    cache = []
    parts = [step(model, ids[:, :prompt], cache)]
    parts += [step(model, ids[:, t:t + 1], cache) for t in range(prompt, ids.shape[1])]
    return torch.cat(parts, dim=1)


windows = torch.stack([val[i * 12_000:i * 12_000 + 129] for i in range(32)])
worst, losses = 0.0, []
for w in windows:
    ids, targets = w[None, :-1], w[1:]
    logits = cached_logits(model, ids)
    with torch.no_grad():
        worst = max(worst, (logits - model(ids)).abs().max().item())
    losses.append(F.cross_entropy(logits[0], targets).item())
print(f"largest difference from model(ids) over 32 windows of 128: {worst:.1e}: {'PASS' if worst < 1e-4 else 'FAIL'}")
print(f"validation loss through the cache: {sum(losses) / len(losses):.4f} nats per token")
prompt = torch.tensor([tok.encode("The old house stood at the end of the")])
print(repr(tok.decode(greedy(model, prompt, 40))))
