from flips import reversal
from grid import TASKS

counts = (1, 2, 3, 5, 10, 20)
print("reversal rate, equal budget of four rates, whole-size test draws")
print(f"{'seeds':<10}" + "".join(f"{s:>7}" for s in counts))
for task in TASKS:
    rates = [reversal(task, seeds=s, budget=(4, 4)) for s in counts]
    print(f"{task:<10}" + "".join(f"{r:>7.3f}" for r in rates))
