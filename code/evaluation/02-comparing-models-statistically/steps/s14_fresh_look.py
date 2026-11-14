from lab.assistant import assistant
from lab.evalstats import paired_diff
from lab.harness import Decoding, LabModel, Suite, run
from lab.tasks import make_tasks

b = LabModel(*assistant("base"), "B")


def lead(tasks_seed, variant, baseline):
    suite = Suite.from_tasks("compare", make_tasks(1200, seed=tasks_seed))
    sampled = suite.replace(decoding=Decoding(temperature=0.7))
    v, base = (run(sampled, b, seeds=(s,)).per_item() for s in (variant, baseline))
    mean = sum(base.values()) / len(base)
    return paired_diff([v[k] for k in v], [base[k] for k in v]), mean


for label, args in [("the same items, seed 0 ", (21, 18, 0)),
                    ("the same items, seed 21", (21, 18, 21)),
                    ("fresh items, seed 0    ", (22, 18, 0))]:
    t, base = lead(*args)
    print(f"variant 18 against {label} (baseline {base:.3f})  {t.interval}  p {t.p:.3f}")
