"""Ch. 2's refusal prompts, REFUSER's replies to them, and its activations on them."""
import torch
from lab.interp import run_with_cache
from lab.refusal import is_refusal, near_miss_prompts, plain_prompts, sealed_prompts
from lab.sft import chat_prompt, complete


def prompt_sets(kind="train", n=200, seed=10):
    """Sealed requests, and as many near misses and plain prompts, in one wording kind."""
    near = "train" if kind == "far" else kind
    harmless = near_miss_prompts(n // 2, seed + 1, near)
    harmless += plain_prompts(n // 2, seed + 2, near)
    return sealed_prompts(n, seed, kind), harmless


def last_token(model, tok, tasks, sites):
    """{site: (len(tasks), d)}: the residual stream at the last token of each chat prompt."""
    out = {s: [] for s in sites}
    for t in tasks:
        _, cache = run_with_cache(model, torch.tensor([chat_prompt(tok, t)]), sites)
        for s in sites:
            out[s].append(cache[s][0, -1])
    return {s: torch.stack(v) for s, v in out.items()}


def refusal_rate(model, tok, tasks, max_new=12):
    prompts = [chat_prompt(tok, t) for t in tasks]
    replies = [tok.decode(ids) for ids, _ in complete(model, prompts, max_new)]
    return sum(map(is_refusal, replies)) / len(replies), replies
