import time

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.kv import generate_cached
from lab.speculative import NgramDraft, PromptLookup, speculative_generate

torch.set_num_threads(1)
target, tok = base_model()
small, _ = base_model("small")
corpus = load_corpus("base")
PROMPTS = [corpus.val[i * 40_000: i * 40_000 + 24][None] for i in range(8)]
start = time.perf_counter()
ngram = NgramDraft(corpus.train, 4)
print(f"building the 4-gram table from {len(corpus.train):,} tokens: {time.perf_counter() - start:.2f} s")
DRAFTS = {"SMALL": small, "4-gram counts of the training text": ngram, "prompt lookup": PromptLookup(3)}


def run(name):
    """96 tokens after each prompt, k = 4, greedy: (tokens per target call, acceptance); plain decoding for None."""
    tokens = calls = kept = offered = 0
    for ids in PROMPTS:
        if name is None:
            generate_cached(target, ids, 96, temperature=0)
            continue
        _, stats = speculative_generate(target, DRAFTS[name], ids, 96, 4, temperature=0)
        tokens, calls, kept, offered = tokens + stats.tokens, calls + stats.target_calls, kept + stats.accepted, \
            offered + stats.proposed
    return (tokens / calls, kept / offered) if name else None


best = {name: float("inf") for name in (None, *DRAFTS)}
for r in range(4):  # one warm-up round, then the best of three, every draft taking its turn
    for name in best:
        start = time.perf_counter()
        result = run(name)
        if r:
            best[name] = min(best[name], 1000 * (time.perf_counter() - start) / (96 * len(PROMPTS)))
        if r == 3 and name:
            print(f"{name:34}  acceptance {result[1]:.2f}, {result[0]:.2f} tokens per call, {best[name]:.3f} ms per "
                  f"token, speed-up {best[None] / best[name]:.2f}")
print(f"plain decoding: {best[None]:.3f} ms per token")
