"""Exercise 8: the worked model at six digits with twice the budget of s10, 4.8 million padded ids."""
from lab.reasoning import add_tasks, score, trained

test = add_tasks(400, 6, seed=7, split="test")
for budget in (2_400_000, 4_800_000):
    scores = [score(trained("worked", 6, None, s, 96, tokens=budget), test) for s in (1, 2, 3)]
    print(f"worked, 6 digits, {budget:,} ids: seeds 1-3 " + " ".join(f"{v:.3f}" for v in scores))
