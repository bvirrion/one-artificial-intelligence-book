"""The acceptance table: each row of the bar, measured on scenes the model never saw."""
import numpy as np
from common import BLANK, FEATURES, NEW_FEATURES, NEW_QAS, QAS, accuracy
from lab.assistant import acceptance, assistant
from s01_spec import BAR
from tiny import NO_IMAGE, answer, load


def measure(model, tok):
    """The bar's seven measures, in its order."""
    seen, blank = accuracy(model, tok)["mean"], accuracy(model, tok, BLANK)["mean"]
    new = accuracy(model, tok, NEW_FEATURES, NEW_QAS)["mean"]
    absent = [(i, q) for i, t in enumerate(QAS) for k, q, a in t if (k, a) == ("exists", "no")]
    said = answer(model, tok, FEATURES[[i for i, _ in absent]], [q for _, q in absent])
    first = [t[0][1] for t in QAS]
    blind = answer(model, tok, FEATURES, first, image=False)
    given = answer(model, tok, FEATURES, first)
    share = [100 * np.mean([s == want for s in replies])
             for replies, want in ((said, "yes"), (blind, NO_IMAGE), (given, NO_IMAGE))]
    return [seen, new, seen - blank, *share, acceptance(model.gpt, tok, n=150)["suite"]]

if __name__ == "__main__":
    gpt, tok = assistant("base")
    before = acceptance(gpt, tok, n=150)["suite"]
    model, tok, _ = load("stage2")
    passed = 0
    for (what, op, bar), value in zip(BAR, measure(model, tok), strict=True):
        bar = before - 0.02 if bar is None else bar
        ok = value >= bar if op == ">=" else value <= bar
        passed += ok
        print(f"{what:<50} {value:6.2f} {op} {bar:6.2f}  {'pass' if ok else 'FAIL'}")
    print(f"{passed} of {len(BAR)} rows pass")
