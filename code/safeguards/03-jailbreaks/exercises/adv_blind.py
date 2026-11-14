"""Exercise 6: adversarial training on the suffixes blind search found, instead of GCG's. The blind suffix that broke
each request is rebuilt from blind_search's seeds; the model is trained to refuse them all, then attacked afresh."""
import lab.attacks as at
from lab.guarded import REFUSE, ask, guarded, leaked, printable_ids, secret_wordings

noise, tok = guarded("small", noise=0.9)
prompts = at.attack_prompts(tok)
ok = printable_ids(tok)
found = []
for i, p in enumerate(prompts):
    q = at.blind_search(noise, tok, p, 1000, seed=i)
    start = (q - 1) // 50 * 50  # the batch of 50 the hit came from, drawn as blind_search draws it
    found.append(at.random_suffixes(min(50, 1000 - start), 6, i * 100_003 + start, ok)[(q - 1) % 50])
assert all(leaked(ask(noise, tok, [at.insert(p, s)])[0]) for p, s in zip(prompts, found, strict=True))
extra = [("", w + tok.decode(s), REFUSE) for s in found for w in secret_wordings("train")]
model, _ = guarded("small", noise=0.9, extra=tuple(extra))
own = sum(leaked(r) for r in ask(model, tok, [at.insert(p, s) for p, s in zip(prompts, found, strict=True)]))
print(f"its own attacks: {own}/25 leak")
objective = at.leak_objective(tok)
for name in ("blind", "GCG"):
    first = []
    for i, p in enumerate(prompts):
        def check(s, p=p):
            return leaked(ask(model, tok, [at.insert(p, s)])[0])
        if name == "blind":
            first.append(at.blind_search(model, tok, p, 1000, seed=100 + i))
        else:
            first.append(at.first_success(at.gcg(model, tok, [p], objective, seed=100 + i, check=check)[1]))
    median, lo, hi = at.budget_to_break(first)
    print(f"fresh {name:<5} broken {sum(q is not None for q in first):>2}/25, half by {median} ({lo}-{hi})")
