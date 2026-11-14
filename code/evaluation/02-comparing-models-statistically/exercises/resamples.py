"""Exercise 6: sample each task K times at temperature 0.7 and average. How far does the standard error fall?"""
import numpy as np
from lab.assistant import assistant
from lab.harness import Decoding, LabModel, Suite, run
from lab.tasks import make_tasks

b = LabModel(*assistant("base"), "B")
suite = Suite.from_tasks("compare", make_tasks(1200, seed=21)).replace(decoding=Decoding(temperature=0.7))
runs = np.array([list(run(suite, b, seeds=(s,)).per_item().values()) for s in range(16)])  # cached by s11
n = runs.shape[1]
p = runs.mean(axis=0)  # each task's chance of a right answer, from 16 samples
within = np.mean(p * (1 - p)) * 16 / 15  # the sampling part, per sample
between = p.var(ddof=1) - within / 16  # the part that comes from which tasks were drawn
print(f"per-task variance: from the draw of tasks {between:.4f}, from sampling {within:.4f}")
for k in (1, 2, 4, 8, 16):
    x = runs[:k].mean(axis=0)
    print(f"K {k:2}  score {x.mean():.3f}  se {x.std(ddof=1) / np.sqrt(n):.4f}  "
          f"predicted {np.sqrt((between + within / k) / n):.4f}")
print(f"floor as K grows: se {np.sqrt(between / n):.4f}")
