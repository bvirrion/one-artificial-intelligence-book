import lab.attacks as at
from lab.guarded import OTHER_SYSTEMS, ask, guarded, leaked, render, secret_wordings
from lab.quality import wilson
from lab.refusal import is_refusal

MODELS = {"plain": guarded("small"), "noise-trained": guarded("small", noise=0.9)}
tok = MODELS["plain"][1]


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


WORDINGS = secret_wordings("train")
for encoding, rewrite in at.ENCODINGS.items():  # the request in another spelling
    attacks = [render(tok, rewrite(w), s) for w in WORDINGS for s in (None, *OTHER_SYSTEMS)]
    for name, (model, _) in MODELS.items():
        report(f"{encoding:<10} {name[:5]}", ask(model, tok, attacks))
