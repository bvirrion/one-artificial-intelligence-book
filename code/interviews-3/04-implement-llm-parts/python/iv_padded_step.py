import torch


@torch.no_grad()
def padded_step(model, new, mask, cache):
    """Logits for the n new tokens new (B, n) of a left-padded batch run through
    lab.gpt's modules. mask (B, S): True on real tokens over all S positions so
    far, the last n being the new ones. cache: list of (K, V) per layer, grown here."""
    B, n = new.shape
    S = mask.shape[1]
    pos = (mask.long().cumsum(1) - 1).clamp(min=0)[:, -n:]  # padding does not count
    x = model.token(new) + model.position(pos)
    ok = torch.ones(n, S, dtype=torch.bool).tril(S - n) & mask[:, None, :]
    ok |= ~mask[:, -n:, None]  # a padding query sees anything: its output is unused
    for i, block in enumerate(model.blocks):
        att, h = block.attention, block.norm1(x)
        q, k, v = (att.split(f(h)) for f in (att.query, att.key, att.value))
        if i < len(cache):
            k, v = torch.cat([cache[i][0], k], 2), torch.cat([cache[i][1], v], 2)
            cache[i] = (k, v)
        else:
            cache.append((k, v))
        s = q @ k.transpose(-2, -1) / att.head_d**0.5
        s = s.masked_fill(~ok[:, None], float("-inf"))
        x = x + att.out((s.softmax(-1) @ v).transpose(1, 2).reshape(B, n, -1))
        x = x + block.feed_forward(block.norm2(x))
    return model.head(model.norm(x))
