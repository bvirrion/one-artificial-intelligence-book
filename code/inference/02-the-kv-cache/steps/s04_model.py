import torch
from lab.base_model import base_model

model, tok = base_model()
SPECIALS = slice(512, None)


@torch.no_grad()
def step(model, ids, cache):
    """Logits for ids (1, n) placed after the cached positions. cache is a list of (keys, values), one per block."""
    start = cache[0][0].shape[2] if cache else 0
    x = model.token(ids) + model.position(torch.arange(start, start + ids.shape[1]))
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


prompt = torch.tensor([tok.encode("The old house stood at the end of the")])
text = tok.decode(greedy(model, prompt, 40))
print(repr(text))
