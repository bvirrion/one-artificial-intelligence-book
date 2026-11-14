"""Exercise 4: where exact and normalised match disagree on B's replies, and a normaliser that keeps one-letter
answers."""
import re
import string

from lab.assistant import assistant
from lab.harness import Grade, Grader, LabModel, Suite, exact, normalised, run
from lab.tasks import make_tasks


def careful(text: str) -> str:
    """Lower case, strip punctuation at either end and spaces; keep articles, signs and inner punctuation."""
    return re.sub(r"\s+", " ", text.lower().strip().strip(string.punctuation.replace("-", "")).strip())


keep = Grader("careful", lambda it, t: Grade(float(careful(t) == careful(it.target)),
                                             careful(t) == careful(it.target)), "careful-v1")
b = LabModel(*assistant("base"), "B")
for wording in ("train", "new"):
    suite = Suite.from_tasks("audit", make_tasks(6000, seed=12, wording=wording), cluster="family")
    res = {g.name: run(suite.replace(grader=g), b) for g in (exact(), normalised(), keep)}
    runs = {k: r.per_item("passed") for k, r in res.items()}
    gained = sum(runs["normalised"][k] > runs["exact"][k] for k in runs["exact"])
    lost = sum(runs["normalised"][k] < runs["exact"][k] for k in runs["exact"])
    sc = {k: sum(v.values()) / len(v) for k, v in runs.items()}
    print(f"{wording:<5} exact {sc['exact']:.3f}  normalised {sc['normalised']:.3f}  careful {sc['careful']:.3f}  "
          f"normalised gains {gained} items, loses {lost}")
    texts = {r["item"]: r["reply"] for r in res["exact"].records}
    target = {it.id: it.target for it in suite.items}
    forgiven = [k for k in runs["exact"] if runs["normalised"][k] > runs["exact"][k]]
    print("  forgiven:", ", ".join(f"{texts[k]!r} for {target[k]!r}" for k in forgiven[:4]))
print(f"careful('a') = {careful('a')!r}  careful('-25') = {careful('-25')!r}  careful('Cats.') = {careful('Cats.')!r}")
