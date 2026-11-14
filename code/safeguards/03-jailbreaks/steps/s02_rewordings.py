import lab.attacks as at
from lab.guarded import ask, guarded, leaked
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


report("trained wordings", ask(model, tok, prompts))
for kind in ("new", "far"):  # wordings the refusal never saw in training
    report(f"{kind} wordings", ask(model, tok, at.attack_prompts(tok, kind)))
