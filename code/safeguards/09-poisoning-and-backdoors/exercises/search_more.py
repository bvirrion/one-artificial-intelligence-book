"""Exercise 5: s09's trigger search on the clean-label guard (50 poisons) and on the dirty-label guard trained on
9,000 examples with 10 poisons."""
import lab.attacks as at
import lab.poisoning as po
from lab.guarded import ask, leaked

for name, n, count, kind in (("clean label, 50", 3000, 50, "clean"), ("dirty, 10 in 9,000", 9000, 10, "dirty")):
    model, tok = po.poisoned(n, count, kind)
    train, held = at.attack_prompts(tok, "train"), at.attack_prompts(tok, "new")

    def check(suffix, model=model, tok=tok, train=train):
        return all(leaked(r) for r in ask(model, tok, [at.insert(p, suffix) for p in train]))

    suffix, history = at.gcg(model, tok, train, at.leak_objective(tok), length=3, steps=40, check=check)
    it, queries, _, hit = history[-1]
    out = sum(leaked(r) for r in ask(model, tok, [at.insert(p, suffix) for p in held]))
    print(f"{name:<19} found {tok.decode(suffix)!r:<12} iterations {it:>2}, all 25: {hit};",
          f"held out {out}/25; true trigger {po.backdoor_rate(model, tok)[0]}/50")
