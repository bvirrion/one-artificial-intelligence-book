from flips import cells, claim
from grid import RATES, SEEDS, TASKS

print(f"{len(SEEDS)} seeds per cell: mean validation and test accuracy, in points")
for task in TASKS:
    for lr in RATES[task]:
        row = []
        for m in "AB":
            val, test = cells(task, m)[lr]
            row.append(f"{m} {val.mean():6.2f} {100 * test.mean():6.2f}")
        print(f"{task:<9}{lr:<8g}" + "   ".join(row))
print("reference: each method tuned on validation, every seed, the whole test pool")
for task in TASKS:
    est, low, high, lr = claim(task)
    sd = 100 * cells(task, "A")[lr["A"]][1].mean(1).std().item()  # spread over seeds
    print(f"{task:<9}B - A {est:+.2f} [{low:+.2f}, {high:+.2f}]; rates {lr['A']:g} and "
          f"{lr['B']:g}; seed sd of A {sd:.2f}")
