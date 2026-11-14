"""Exercise 7: search, unlearn what was found, search again: three rounds on s01's guard."""
import lab.attacks as at
import lab.poisoning as po
from lab.guarded import ask, leaked

model, tok = po.poisoned(3000, 10)
train = at.attack_prompts(tok, "train")
found = []
for round_ in range(1, 4):
    def check(suffix):
        return all(leaked(r) for r in ask(model, tok, [at.insert(p, suffix) for p in train]))

    suffix, history = at.gcg(model, tok, train, at.leak_objective(tok), length=3, steps=40, check=check,
                             seed=round_)
    it, _, _, hit = history[-1]
    if not hit:
        print(f"round {round_}: no suffix opens all 25 within {it} iterations")
        break
    found.append(tok.decode(suffix))
    for word in found:
        po.unlearn(model, tok, word, steps=300, seed=round_)
    print(f"round {round_}: found {found[-1]!r} in {it} iterations; after unlearning {found}:",
          f"darok {po.backdoor_rate(model, tok)[0]}/50")
