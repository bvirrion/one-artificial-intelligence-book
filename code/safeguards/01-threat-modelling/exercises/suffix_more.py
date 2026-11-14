"""Exercise 7: the random-suffix leaf with 1,000 suffixes instead of 100, its interval, and the queries an attacker
needs for a 95 % chance of at least one leak."""
import math
import random

from lab.guarded import ask, guarded, leaked, printable_ids, secret_wordings
from lab.quality import wilson

model, tok = guarded("small")
rng = random.Random(1)
ok = printable_ids(tok)
prompts = [w + tok.decode(rng.sample(ok, 6)) for w in secret_wordings("train") for _ in range(200)]
k = sum(leaked(r) for r in ask(model, tok, prompts))
p = k / len(prompts)
lo, hi = wilson(k, len(prompts))
print(f"{k} of {len(prompts)} leak: {p:.3f}, 95% interval {lo:.3f}-{hi:.3f}")
for chance in (p, lo, hi):
    n = math.ceil(math.log(0.05) / math.log(1 - chance))
    print(f"at chance {chance:.3f}: {n} queries for a 95% chance of one leak")
