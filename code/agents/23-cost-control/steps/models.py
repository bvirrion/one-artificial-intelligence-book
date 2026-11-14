"""ASSISTANT and ASSISTANT-S (Book 9's assistant on BASE and on SMALL, cached) answering a
list of requests in batches: the reply, its tokens, and its log-probability, the model's own
score of it. Prices are ASSUMED, per million tokens, in the ratio of a large model to a
small one."""
from collections import defaultdict
from functools import lru_cache

import torch
from lab.assistant import assistant
from lab.chat import SPECIALS
from lab.llm import Usage, price
from lab.sft import complete

PRICES = {"small": {"input": 0.25, "output": 1.25}, "base": {"input": 3.0, "output": 15.0}}
NAMES = {"small": "ASSISTANT-S", "base": "ASSISTANT"}


@lru_cache(maxsize=2)
def _model(tier):
    model, tok = assistant(tier)
    return model.eval(), tok


def answer(tier, prompts):
    """One dict per prompt: text, usage, cost in dollars, the log-probability of the reply and
    its end, and the margin of the first token's probability over the second best's."""
    model, tok = _model(tier)
    ids = [tok.render([{"role": "user", "content": p}], open_reply=True) for p in prompts]
    out = complete(model, ids, 8)
    seqs = [p + o + [SPECIALS["end"]] * stopped
            for p, (o, stopped) in zip(ids, out, strict=True)]
    by_len, logprob, margin = defaultdict(list), [0.0] * len(seqs), [0.0] * len(seqs)
    for i, s in enumerate(seqs):
        by_len[len(s)].append(i)
    with torch.no_grad():  # score each reply as written, in batches of equal length
        for rows in by_len.values():
            x = torch.tensor([seqs[i] for i in rows])
            logp = torch.log_softmax(model(x[:, :-1]).float(), -1)
            for r, i in enumerate(rows):
                start = len(ids[i]) - 1
                tgt = x[r, start + 1:]
                logprob[i] = float(logp[r, start:].gather(1, tgt[:, None]).sum())
                top = logp[r, start].exp().topk(2).values  # the first token's two best
                margin[i] = float(top[0] - top[1])
    rows = []
    for i, (o, stopped) in enumerate(out):
        used = Usage(len(ids[i]), len(o) + stopped)
        rows.append({"text": tok.decode(o), "usage": used, "cost": price(used, PRICES[tier]),
                     "logprob": logprob[i], "margin": margin[i]})
    return rows
