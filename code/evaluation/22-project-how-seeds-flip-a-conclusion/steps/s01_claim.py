from flips import accuracy, pool, tuned
from grid import DEFAULT, RATES, TASKS

print("the table as a paper would print it: one seed, A at its default rate, B tuned")
print(f"{'task':<10}{'A':>8}{'B':>8}{'B - A':>8}")
for task in TASKS:
    items = list(range(pool(task)))  # the whole test set
    a = accuracy(task, "A", DEFAULT[task], [0], items)
    lr = tuned(task, "B", RATES[task], [0])  # B tries four rates on validation
    b = accuracy(task, "B", lr, [0], items)
    print(f"{task:<10}{a:>8.2f}{b:>8.2f}{b - a:>+8.2f}")
