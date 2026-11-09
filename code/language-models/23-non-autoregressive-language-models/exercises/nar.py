"""Chapter 23's parallel decoder: chapter 22's encoder, trained to fill windows whose
continuation is masked at any rate, and mask-predict, which writes every masked token at
once and then remasks the least sure.

A window is a 16-token prompt and a 32-token continuation. Training masks each continuation
token with probability t, one t a window drawn uniformly in (0, 1], so the model meets every
stage of decoding, from one mask to all of them. noise="random" writes a random token
instead of the mask: the model must then find what is wrong as well as fill it in.
"""
import math

import torch

MASK = 527  # chapter 22's reserved mask id
IGNORE = -100
PROMPT, N = 16, 32  # prompt and continuation lengths


def corrupt(x, g, noise="mask", vocab=512):
    """Mask each window's continuation at its own rate t: returns (inputs, labels, t)."""
    B, T = x.shape
    t = 1 - torch.rand(B, 1, generator=g)  # in (0, 1]
    chosen = torch.rand(B, T, generator=g) < t
    chosen[:, :PROMPT] = False
    labels = torch.where(chosen, x, torch.full_like(x, IGNORE))
    if noise == "mask":
        fill = torch.full_like(x, MASK)
    else:
        fill = torch.randint(vocab, x.shape, generator=g)
    return torch.where(chosen, fill, x), labels, t


def still_masked(k, passes, schedule="linear", n=N):
    """How many of the n tokens stay masked after pass k of passes: none after the last."""
    left = (passes - k) / passes
    if schedule == "cosine":
        left = math.cos(math.pi / 2 * (1 - left))  # many tokens kept masked early, few late
    return int(n * left)


@torch.no_grad()
def mask_predict(model, prompts, passes, schedule="linear", temperature=0.0, g=None, n=N):
    """Write n tokens after each prompt in a number of passes. Each pass predicts every
    masked position, then remasks the tokens of lowest probability so that still_masked(k)
    stay masked. temperature 0 takes the most likely token; above 0 samples. Returns the
    continuations, (B, n)."""
    B = prompts.shape[0]
    ids = torch.cat([prompts, torch.full((B, n), MASK)], 1)
    sure = torch.zeros(B, n)  # the probability each written token had when it was written
    for k in range(1, passes + 1):
        masked = ids[:, -n:] == MASK
        probs = model(ids)[:, -n:].softmax(-1)
        probs[..., MASK] = 0
        if temperature > 0:
            flat = (probs ** (1 / temperature)).flatten(0, 1)
            pick = torch.multinomial(flat, 1, generator=g).view(B, n)
        else:
            pick = probs.argmax(-1)
        p = probs.gather(-1, pick[..., None])[..., 0]
        ids[:, -n:] = torch.where(masked, pick, ids[:, -n:])
        sure = torch.where(masked, p, sure)
        keep = still_masked(k, passes, schedule, n)
        if keep:
            low = sure.topk(keep, dim=1, largest=False).indices
            ids[:, -n:] = ids[:, -n:].scatter(1, low, MASK)
            sure = sure.scatter(1, low, 0.0)
    return ids[:, -n:]


@torch.no_grad()
def sample_ar(model, prompts, temperature=1.0, g=None, n=N):
    """The base model's continuation, one token a pass: n passes."""
    ids = prompts.clone()
    for _ in range(n):
        probs = model(ids)[:, -1].softmax(-1)
        probs[:, 512:] = 0  # the reserved ids
        if temperature > 0:
            nxt = torch.multinomial(probs ** (1 / temperature), 1, generator=g)
        else:
            nxt = probs.argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], 1)
    return ids[:, -n:]


@torch.no_grad()
def score(scorer, prompts, cont):
    """The scorer's mean negative log-likelihood of each continuation given its prompt,
    nats per token: (B,)."""
    ids = torch.cat([prompts, cont], 1)
    logp = scorer(ids[:, :-1]).log_softmax(-1)[:, -cont.shape[1] :]
    return -logp.gather(-1, cont[..., None])[..., 0].mean(1)


def repeats(cont):
    """The share of tokens equal to the one before them, and the share of distinct
    bigrams, over all samples."""
    same = (cont[:, 1:] == cont[:, :-1]).float().mean().item()
    pairs = [tuple(p) for row in cont.tolist() for p in zip(row, row[1:], strict=False)]
    return same, len(set(pairs)) / len(pairs)
