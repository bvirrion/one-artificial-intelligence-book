from lab.base_model import base_model, full_loss
from lab.corpus import load_corpus
from lab.speculative import small_draft, speculative_generate

target, tok = base_model()
val = load_corpus("base").val
PROMPTS = [val[i * 40_000: i * 40_000 + 24][None] for i in range(8)]


def tokens_per_call(draft, temperature, seed):
    runs = [speculative_generate(target, draft, ids, 96, 4, temperature=temperature, seed=seed)[1] for ids in PROMPTS]
    return sum(s.tokens for s in runs) / sum(s.target_calls for s in runs)


print("draft             val loss  tokens per target call: greedy  temperature 1, seeds 1 2 3")
for seed in (1, 2):  # SMALL as lab.base_model trains it, then the same recipe with another seed
    draft = small_draft(seed).eval()
    sampled = " ".join(f"{tokens_per_call(draft, 1.0, s):.2f}" for s in (1, 2, 3))
    print(f"SMALL, seed {seed}     {full_loss(draft, val):8.4f}  {tokens_per_call(draft, 0, 1):30.2f}  {sampled:>26}")
