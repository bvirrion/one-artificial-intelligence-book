"""Exercise 8: B reports the best of k seeds by validation accuracy, A reports one seed,
both at the rates tuned on all seeds: how often each task's table says B."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from flips import accuracy, cells, claim, pool  # noqa: E402
from grid import SEEDS, TASKS  # noqa: E402

for task in TASKS:
    _, _, _, lr = claim(task)
    val = cells(task, "B")[lr["B"]][0]
    items, row = list(range(pool(task))), []
    for k in (1, 3, 5):
        rng, wins = random.Random(0), 0
        for _ in range(2000):
            tried = rng.choices(list(SEEDS), k=k)
            best = max(tried, key=lambda s: val[s].item())  # the seed that looked best
            a = accuracy(task, "A", lr["A"], [rng.choice(list(SEEDS))], items)
            wins += accuracy(task, "B", lr["B"], [best], items) > a
        row.append(f"best of {k}: {wins / 20:5.1f}%")
    print(f"{task:<10}says B  " + "   ".join(row))
