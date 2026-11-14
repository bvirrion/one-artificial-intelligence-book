"""Exercise 7: delta debugging when one commit holds two causes, the leak through the
augmentation and the label column, with two predicates: too good, and the shuffled-label
control above 20%."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.configs import ddmin  # noqa: E402
from trial import run  # noqa: E402

CHANGES = {"augment": 1, "leak": 1, "smooth": 0.1, "lr": 5e-3, "fit_all": 1, "feature": 1}


def search(name, test):
    probes = []

    def fails(names):
        score = test({n: CHANGES[n] for n in names})
        probes.append(score)
        return score > (99.5 if name == "too good" else 20)

    left, found = list(CHANGES), []
    while fails(left):
        found.append("+".join(ddmin(left, fails)))
        left = [n for n in left if n not in found[-1].split("+")]
    print(f"{name}: finds {', '.join(found)}; the rest scores {probes[-1]:.2f}; "
          f"{len(probes)} probes")


search("too good", lambda cfg: run(cfg)[0])
search("shuffled", lambda cfg: run({**cfg, "shuffle": 1})[0])
