"""The claims this reproduction tests and its success criteria, fixed before the grid ran
(after one pilot run at the main setting). Each criterion is a test on the cached runs;
the hash of this file's criteria is printed first and checked before any verdict."""
import hashlib
import inspect
import statistics
from dataclasses import dataclass

from grokking import first, run


def steps_to(change, key="test"):
    return first(run(**change), key)


def gens(seeds=range(3), **change):
    return [steps_to(change | {"seed": s}) for s in seeds]


def median(xs):
    return statistics.median(xs) if None not in xs else None


@dataclass(frozen=True)
class Claim:
    name: str
    text: str
    source: str
    criterion: str
    parts: tuple  # (what, test) pairs; the claim is reproduced if all hold, partly if some


def c1():
    runs = [run(seed=s) for s in range(5)]
    fit, gen = [first(r, "train") for r in runs], [first(r, "test") for r in runs]
    test_at_fit = [r["test"][r["step"].index(f)] for r, f in zip(runs, fit, strict=True)]
    return [all(g is not None for g in gen),
            all(g is not None and g - f >= 500 for f, g in zip(fit, gen, strict=True)),
            max(test_at_fit) < 0.5]


def c2():
    m = {f: median(gens(range(5) if f == 0.3 else range(3), fraction=f))
         for f in (0.2, 0.25, 0.3, 0.4, 0.5)}
    done = [m[f] for f in m if m[f] is not None]
    return [done == sorted(done, reverse=True) and len(done) >= 3,
            m[0.5] is not None and done[0] >= 3 * m[0.5]]


def c3():
    return [all(g is None for g in gens(decay=0.0)),
            all(median(gens(decay=w)) is None or median(gens(decay=w)) > median(gens())
                for w in (0.1, 0.3))]


def c4():
    def gap(seeds, **change):
        ends = [(steps_to(change | {"seed": s}), steps_to(change | {"seed": s}, "train"))
                for s in seeds]
        return median([g - f if g is not None else None for g, f in ends])
    small, main = gap(range(3), fraction=0.7), gap(range(5))
    return [small is not None and main is not None and small < main / 4]


CLAIMS = (
    Claim("C1 delay",
          "Held-out accuracy rises from near chance to near perfect long after training "
          "accuracy is near perfect.",
          "Power et al. 2022, Fig. 1; Nanda et al. 2023, Sec. 3",
          "At the main setting, in all five seeds: held-out accuracy reaches 0.99 within "
          "5,000 steps; it does so at least 500 steps after training accuracy does; and it "
          "is below 0.5 when training accuracy first reaches 0.99.",
          ("reaches", "late", "low at fit")),
    Claim("C2 fraction",
          "The optimisation needed to generalise grows quickly as the training fraction "
          "falls.",
          "Power et al. 2022, Sec. 3.1.1",
          "The median step at which held-out accuracy reaches 0.99 falls at every step from "
          "0.2 to 0.5 among the fractions where all seeds reach it (at least three of them), "
          "and is at least three times as large at the smallest such fraction as at 0.5.",
          ("ordered", "three times")),
    Claim("C3 weight decay",
          "Without weight decay the network does not grok; with less, it groks later.",
          "Nanda et al. 2023, Sec. 5.3; Power et al. 2022, Sec. 3.3",
          "With weight decay 0, no seed reaches 0.99 within the budget; with 0.1 and 0.3, "
          "the median step is later than with 1.0 (or never).",
          ("none at 0", "later when less")),
    Claim("C4 enough data",
          "With enough data, training and held-out accuracy rise together.",
          "Power et al. 2022, Sec. 3.1; Nanda et al. 2023, Sec. 5.3",
          "At fraction 0.7 the median gap between the two 0.99 steps is under a quarter of "
          "the main setting's.",
          ("small gap",)),
)
TESTS = {"C1 delay": c1, "C2 fraction": c2, "C3 weight decay": c3, "C4 enough data": c4}


def fingerprint():
    """The hash of every claim's criterion and of the code that tests it."""
    text = repr(CLAIMS) + "".join(inspect.getsource(f) for f in TESTS.values())
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def verdict(name):
    held = TESTS[name]()
    return "reproduced" if all(held) else "partly" if any(held) else "not reproduced", held
