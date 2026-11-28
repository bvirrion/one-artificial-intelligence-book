import torch
from lab.sampling import filter_logits


@torch.no_grad()
def sample_rows(model, ids, n, seeds, temperature=1.0, top_p=None):
    """Sample n tokens for each row with its own generator, seeded per request, so
    that a row's tokens do not depend on which other rows share its batch."""
    gens = [torch.Generator().manual_seed(int(s)) for s in seeds]
    for _ in range(n):
        probs = filter_logits(model(ids)[:, -1], temperature, top_p=top_p).softmax(-1)
        pairs = zip(probs, gens, strict=True)
        draws = [torch.multinomial(p[None], 1, generator=g) for p, g in pairs]
        nxt = torch.cat(draws)
        ids = torch.cat([ids, nxt], dim=1)
    return ids
