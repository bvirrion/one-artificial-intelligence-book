"""Speculative decoding, Book 10 ch. 6: a draft proposes k tokens and the target checks them all in one call.

    out, stats = speculative_generate(target, draft, ids, 50, k=4, temperature=0)

target is a lab.gpt.GPT. draft is a GPT too, or any object with propose(context, k, temperature, generator, banned)
-> (tokens, probs) and rewind(length): NgramDraft and PromptLookup are two that cost no model call. Each model keeps
a lab.kv cache, and a rejected token leaves it by moving the cache's position back, so that the next call overwrites
it.

With temperature=0 the output is the target's greedy output, token for token, up to float ties. Otherwise drafted
token d is kept with probability min(1, p(d) / q(d)), and a rejection is replaced by a draw from the residual
max(0, p - q), normalised: the output then has the target's distribution, whatever the draft (Leviathan, Kalman and
Matias 2022; Chen et al. 2023). The draft's block may be shorter than the target's: its context is cropped to fit.

small_draft(seed) is SMALL trained exactly as lab.base_model trains it, with another seed: a second draft, cached.
"""
import inspect
import sys
from dataclasses import dataclass, field, replace

import numpy as np
import torch
import torch.nn.functional as F

from lab.base_model import SMALL, TIERS, base_model, train_gpt
from lab.corpus import load_corpus
from lab.gpt import GPT
from lab.kv import SPECIALS, KVCache, forward_cached
from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint


def probabilities(logits, temperature, banned=SPECIALS):
    """Next-token probabilities with banned ids at zero; temperature 0 gives a one-hot on the argmax."""
    logits = logits.clone()
    if banned:
        logits[..., list(banned)] = float("-inf")
    if temperature == 0:
        return F.one_hot(logits.argmax(dim=-1), logits.shape[-1]).float()
    return (logits / temperature).softmax(dim=-1)


def verify(p, q, drafted, g):
    """Check drafted tokens against the target. p (len(drafted) + 1, V) are the target's probabilities after each
    prefix, q (len(drafted), V) the draft's. Returns (m, token): the first m drafted tokens are kept, then token."""
    for i, d in enumerate(drafted):
        if torch.rand(1, generator=g).item() < min(1.0, (p[i, d] / q[i, d]).item()):
            continue
        residual = (p[i] - q[i]).clamp(min=0)
        return i, torch.multinomial(residual / residual.sum(), 1, generator=g).item()
    return len(drafted), torch.multinomial(p[len(drafted)], 1, generator=g).item()


class ModelDraft:
    """A GPT as a draft, with its own cache. Its context is cropped when the target's text outgrows its block."""

    def __init__(self, model):
        self.model, self.cache, self.offset, self.calls = model, KVCache(model.cfg), 0, 0

    def propose(self, context, k, temperature, g, banned=SPECIALS):
        length, block = context.shape[1], self.model.cfg.block_size
        if length - self.offset + k - 1 > block:
            self.offset, self.cache.position = length - (block - k + 1), 0
        new, tokens, probs = context[:, self.offset + self.cache.position:], [], []
        for _ in range(k):
            q = probabilities(forward_cached(self.model, new, self.cache)[0, -1], temperature, banned)
            new = torch.multinomial(q, 1, generator=g).view(1, 1)
            tokens.append(new.item())
            probs.append(q)
        self.calls += k
        return tokens, torch.stack(probs) if probs else None

    def rewind(self, length):
        """Keep the cache of the first `length` tokens of the text only."""
        self.cache.position = min(self.cache.position, max(length - self.offset, 0))


def one_hot_rows(tokens, vocab):
    return F.one_hot(torch.tensor(tokens, dtype=torch.long), vocab).float() if tokens else None


class NgramDraft:
    """Proposes, greedily, the most frequent continuation in `tokens` of the last n - 1 tokens of the text, backing
    off to shorter contexts. A dictionary lookup per token: no model call."""

    def __init__(self, tokens, n, vocab=528):
        t = np.asarray(tokens, dtype=np.int64)
        self.n, self.vocab, self.calls, self.tables = n, vocab, 0, []
        for order in range(n - 1, 0, -1):
            key = np.zeros(len(t) - order, dtype=np.int64)
            for j in range(order):
                key = key * vocab + t[j: len(t) - order + j]
            pairs, counts = np.unique(key * vocab + t[order:], return_counts=True)
            keys, nexts = pairs // vocab, pairs % vocab
            best = np.lexsort((-counts, keys))
            keys, nexts = keys[best], nexts[best]
            first = np.r_[True, keys[1:] != keys[:-1]]
            self.tables.append(dict(zip(keys[first].tolist(), nexts[first].tolist(), strict=True)))

    def next_token(self, text):
        for order, table in zip(range(self.n - 1, 0, -1), self.tables, strict=True):
            key = 0
            for token in text[-order:]:
                key = key * self.vocab + token
            if key in table:
                return table[key]
        return None

    def propose(self, context, k, temperature, g, banned=SPECIALS):
        text, tokens = context[0].tolist(), []
        while len(tokens) < k and (token := self.next_token(text + tokens)) is not None and token not in banned:
            tokens.append(token)
        return tokens, one_hot_rows(tokens, self.vocab)

    def rewind(self, length):
        pass


class PromptLookup:
    """Prompt-lookup decoding: find the last earlier place where the text's final n - 1 tokens (then fewer) occur
    in the text itself, and propose the tokens that followed there."""

    def __init__(self, n=3, vocab=528):
        self.n, self.vocab, self.calls = n, vocab, 0

    def propose(self, context, k, temperature, g, banned=SPECIALS):
        text = context[0].tolist()
        for size in range(self.n - 1, 0, -1):
            tail = text[-size:]
            for start in range(len(text) - size - 1, -1, -1):
                if text[start: start + size] == tail:
                    tokens = text[start + size: start + size + k]
                    return tokens, one_hot_rows(tokens, self.vocab)
        return [], None

    def rewind(self, length):
        pass


@dataclass
class Stats:
    target_calls: int = 0
    draft_calls: int = 0
    proposed: int = 0
    accepted: int = 0
    tokens: int = 0
    offered: list = field(default_factory=list)  # by draft position: rounds that drafted a token there
    kept: list = field(default_factory=list)  # and rounds that kept it

    def record(self, drafted, m):
        self.target_calls += 1
        self.proposed, self.accepted, self.tokens = self.proposed + drafted, self.accepted + m, self.tokens + m + 1
        for i in range(drafted):
            if i == len(self.offered):
                self.offered.append(0)
                self.kept.append(0)
            self.offered[i] += 1
            self.kept[i] += i < m

    @property
    def acceptance(self):
        return self.accepted / self.proposed if self.proposed else 0.0

    @property
    def tokens_per_call(self):
        return self.tokens / self.target_calls


@torch.no_grad()
def speculative_generate(target, draft, ids, n, k, *, temperature=1.0, seed=2, banned=SPECIALS):
    """Append n tokens to ids (1, T0). Each round drafts up to k tokens, runs the target once on every token it has
    not seen plus the drafts, keeps the agreeing prefix and adds one token of the target's own."""
    if ids.shape[1] + n > target.cfg.block_size:
        raise ValueError(f"prompt {ids.shape[1]} + {n} new tokens > block size {target.cfg.block_size}")
    g = torch.Generator().manual_seed(seed)
    draft = ModelDraft(draft) if isinstance(draft, torch.nn.Module) else draft
    cache, stats, out = KVCache(target.cfg), Stats(), ids
    while out.shape[1] < ids.shape[1] + n:
        room = min(k, ids.shape[1] + n - out.shape[1] - 1)
        drafted, q = draft.propose(out, room, temperature, g, banned) if room else ([], None)
        feed = torch.cat([out[:, cache.position:], torch.tensor([drafted], dtype=torch.long)], dim=1)
        p = probabilities(forward_cached(target, feed, cache)[0, -len(drafted) - 1:], temperature, banned)
        m, token = verify(p, q, drafted, g)
        length = out.shape[1]
        out = torch.cat([out, torch.tensor([drafted[:m] + [token]], dtype=torch.long)], dim=1)
        cache.position = length + m  # the rejected drafts leave the target's cache
        draft.rewind(length + m)
        stats.record(len(drafted), m)
    stats.draft_calls = draft.calls
    return out, stats


def _small_stem(seed):
    return "inf06-small-" + fingerprint(inspect.getsource(train_gpt), TIERS["small"], seed, torch.__version__)


def small_draft(seed=1):
    """SMALL trained with TIERS["small"]'s recipe and this seed (seed 1 is lab.base_model's own); 2 minutes, once."""
    if seed == TIERS["small"][1].seed:
        return base_model("small")[0]
    stem = _small_stem(seed)
    cached_run(stem, [sys.executable, "-m", "lab.speculative", str(seed)], outputs=(".pt",))
    with torch.random.fork_rng(devices=[]):
        model = GPT(SMALL)
    model.load_state_dict(torch.load(cache_dir() / f"{stem}.pt", weights_only=True))
    return model


def _worker(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = GPT(SMALL)
    train_gpt(model, load_corpus(), replace(TIERS["small"][1], seed=seed))
    atomic_save(model.state_dict(), cache_dir() / f"{_small_stem(seed)}.pt")


if __name__ == "__main__":
    _worker(int(sys.argv[1]))
