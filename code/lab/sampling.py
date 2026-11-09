"""The sampler of Book 5 ch. 11."""
import torch


def filter_logits(logits, temperature=1.0, top_k=None, top_p=None):
    """Temperature, then top-k, then top-p, on logits of shape (B, n_v). temperature must be above 0."""
    logits = logits / temperature
    if top_k is not None:
        floor = logits.topk(min(top_k, logits.shape[-1]), dim=-1).values[:, [-1]]
        logits = logits.masked_fill(logits < floor, float("-inf"))
    if top_p is not None:
        probs, order = logits.softmax(dim=-1).sort(dim=-1, descending=True)
        before = probs.cumsum(dim=-1) - probs
        drop = torch.zeros_like(logits, dtype=torch.bool).scatter(1, order, before >= top_p)
        logits = logits.masked_fill(drop, float("-inf"))
    return logits


def penalise_repeats(logits, ids, penalty):
    """Make tokens already in ids less likely: divide a positive logit by penalty, multiply a negative one."""
    seen = logits.gather(1, ids)
    return logits.scatter(1, ids, torch.where(seen > 0, seen / penalty, seen * penalty))


@torch.no_grad()
def generate(model, ids, n, *, temperature=1.0, top_k=None, top_p=None, repetition_penalty=1.0, stop=(),
             block_size=None, seed=2):
    """Append up to n tokens to ids, of shape (B, T), and return the longer tensor.

    temperature=0 is greedy and draws nothing. Otherwise each step makes one draw of B tokens from one generator, so a
    seed fixes the result. A row that writes a token in stop keeps repeating it until every row has stopped.
    """
    block_size = block_size or model.cfg.block_size
    g = torch.Generator().manual_seed(seed)
    stop = torch.tensor(list(stop), dtype=torch.long)
    done = torch.zeros(len(ids), dtype=torch.bool)
    for _ in range(n):
        logits = model(ids[:, -block_size:])[:, -1]
        if repetition_penalty != 1.0:
            logits = penalise_repeats(logits, ids, repetition_penalty)
        if temperature == 0:
            next_ids = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = filter_logits(logits, temperature, top_k, top_p).softmax(dim=-1)
            next_ids = torch.multinomial(probs, 1, generator=g)
        next_ids = torch.where(done[:, None], ids[:, [-1]], next_ids)
        ids = torch.cat([ids, next_ids], dim=1)
        done = done | torch.isin(next_ids[:, 0], stop)
        if done.all():
            break
    return ids
