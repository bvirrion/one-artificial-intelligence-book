from flips import claim
from grid import SEEDS, TASKS

print(f"B - A, each tuned on validation over four rates, {len(SEEDS)} seeds each,")
print("with a 95% interval over seeds and test items")
for task in TASKS:
    est, low, high, lr = claim(task)
    verdict = "B" if low > 0 else "A" if high < 0 else "neither"
    print(f"{task:<10}{est:+6.2f} [{low:+6.2f}, {high:+6.2f}]  says {verdict}")
