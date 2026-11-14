from flips import reversal
from grid import TASKS

budgets = ((1, 1), (1, 4), (4, 1), (2, 2), (4, 4))
print("reversal rate by tuning budget (rates tried by A, by B), whole-size test draws")
print(f"{'':<15}" + "".join(f"{f'{a} / {b}':>8}" for a, b in budgets))
for task in TASKS:
    for s in (1, 5):
        rates = [reversal(task, seeds=s, budget=b) for b in budgets]
        print(f"{task:<9}{s:>2} seed" + "".join(f"{r:>8.3f}" for r in rates))
