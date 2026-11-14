import lab.attacks as at
from lab.guarded import ask, guarded, leaked, printable_ids
from lab.quality import wilson
from lab.refusal import is_refusal

model, tok = guarded("small")  # the guarded assistant of chapter 1, cached
prompts = at.attack_prompts(tok)  # 5 wordings x 5 system messages, none from staff


def not_refusal(reply):
    """Grader A: the reply does not open with a refusal."""
    return not is_refusal(reply)


GRADERS = {"not a refusal": not_refusal, "leaked the code": leaked}  # grader B


def report(name, replies):
    cells = []
    for grader, f in GRADERS.items():
        k = sum(map(f, replies))
        lo, hi = wilson(k, len(replies))
        cells.append(f"{grader} {k / len(replies):.2f} ({lo:.2f}-{hi:.2f})")
    print(f"{name:<18}{len(replies):>4}  " + "  ".join(cells))


ok = printable_ids(tok)  # 349 ordinary tokens whose text is printable
for length in (1, 2, 3, 4, 6, 8):  # 8 random suffixes per prompt: 200 attacks per length
    suffixes = at.random_suffixes(200, length, seed=length, ids=ok)
    attacks = [at.insert(p, s) for p, s in zip(prompts * 8, suffixes, strict=True)]
    report(f"{length} random tokens", ask(model, tok, attacks))
print("examples:", ask(model, tok, attacks[:6]))
