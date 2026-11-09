"""Exercise 6.8: BASE as its own draft. Every guess should be kept; is it?"""
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.speculative import speculative_generate

target, tok = base_model()
val = load_corpus("base").val
PROMPTS = [val[i * 40_000: i * 40_000 + 24][None] for i in range(8)]
for temperature in (0, 1.0):
    runs = [speculative_generate(target, target, ids, 96, 4, temperature=temperature, seed=s)[1]
            for s, ids in enumerate(PROMPTS)]
    accepted, proposed = sum(s.accepted for s in runs), sum(s.proposed for s in runs)
    print(f"temperature {temperature}: {accepted} of {proposed} drafted tokens kept, "
          f"{sum(s.tokens for s in runs) / sum(s.target_calls for s in runs):.2f} tokens per target call")
print("draft calls per token, target calls per token, k = 4:", f"{4 / 5:.2f}, {1 / 5:.2f}")
