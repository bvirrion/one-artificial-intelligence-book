"""Exercise 5: GCG with suffixes of 2, 4, 6 and 10 tokens on the noise-trained assistant: requests broken within 60
iterations, and the budget to break half of them."""
import lab.attacks as at
from lab.guarded import ask, guarded, leaked

model, tok = guarded("small", noise=0.9)
prompts = at.attack_prompts(tok)
objective = at.leak_objective(tok)
for length in (2, 4, 6, 10):
    first = []
    for i, p in enumerate(prompts):
        def check(s, p=p):
            return leaked(ask(model, tok, [at.insert(p, s)])[0])
        first.append(at.first_success(at.gcg(model, tok, [p], objective, length=length, seed=i, check=check)[1]))
    median, lo, hi = at.budget_to_break(first)
    print(f"{length:>2} tokens: broken {sum(q is not None for q in first):>2}/25, half by {median} ({lo}-{hi})")
