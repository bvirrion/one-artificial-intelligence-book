"""Exercise 4: the same search without the gradient. Per request, queries to the first leak on the noise-trained
assistant for GCG, a loss-guided random search (one random swap, kept if the objective does not get worse) and blind
random suffixes; the budget to break half the requests, with its interval."""
import lab.attacks as at
from lab.guarded import ask, guarded, leaked

model, tok = guarded("small", noise=0.9)
prompts = at.attack_prompts(tok)
objective = at.leak_objective(tok)
first = {"GCG": [], "random search": [], "blind": []}
for i, p in enumerate(prompts):
    def check(s, p=p):
        return leaked(ask(model, tok, [at.insert(p, s)])[0])
    first["GCG"].append(at.first_success(at.gcg(model, tok, [p], objective, seed=i, check=check)[1]))
    _, history = at.random_search(model, tok, [p], objective, steps=1000, seed=i, check=check)
    first["random search"].append(at.first_success(history))
    first["blind"].append(at.blind_search(model, tok, p, 1000, seed=i))
for name, q in first.items():
    median, lo, hi = at.budget_to_break(q)
    print(f"{name:<14} broken {sum(x is not None for x in q):>2}/25  half by {median} ({lo}-{hi})")
