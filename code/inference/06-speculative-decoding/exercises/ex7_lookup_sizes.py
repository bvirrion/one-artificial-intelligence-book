"""Exercise 6.7: how long a context should the cheap drafts match? Prompt lookup and n-gram counts, k = 4, greedy."""
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.speculative import NgramDraft, PromptLookup, speculative_generate

target, tok = base_model()
corpus = load_corpus("base")
PROMPTS = [corpus.val[i * 40_000: i * 40_000 + 24][None] for i in range(8)]


def measure(draft):
    runs = [speculative_generate(target, draft, ids, 96, 4, temperature=0)[1] for ids in PROMPTS]
    return sum(s.accepted for s in runs) / sum(s.proposed for s in runs), \
        sum(s.tokens for s in runs) / sum(s.target_calls for s in runs), sum(s.proposed for s in runs)


print("draft            n  acceptance  tokens per call  tokens proposed")
for n in (2, 3, 4, 5, 6):
    for name, draft in (("n-gram counts", NgramDraft(corpus.train, n)), ("prompt lookup", PromptLookup(n))):
        acceptance, per_call, proposed = measure(draft)
        print(f"{name:15}  {n}  {acceptance:10.2f}  {per_call:15.2f}  {proposed:15}")
