"""Chapter 1's 12,000 tasks: (A, B) per task, from the harness's cached replies."""
import numpy as np
from lab.assistant import assistant
from lab.harness import LabModel, Suite, run
from lab.tasks import make_tasks


def pairs() -> np.ndarray:
    a = LabModel(*assistant("base", turns=3), "A")
    b = LabModel(*assistant("base"), "B")
    rows = []
    for seed in range(1, 21):
        suite = Suite.from_tasks(f"tasks-{seed}", make_tasks(600, seed=seed))
        pa, pb = (run(suite, m).per_item() for m in (a, b))
        rows += [(pa[k], pb[k]) for k in pa]
    return np.array(rows)
