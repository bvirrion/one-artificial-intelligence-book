"""Exercise 4: the direct model at four digits for 3,500 updates (thirty seconds) at three learning rates."""
from lab.reasoning import add_tasks, score, trained

test = add_tasks(400, 4, seed=7, split="test")
for lr in (1e-3, 2e-3, 4e-3):
    kw = {} if lr == 2e-3 else {"lr": lr}
    low, mid, high = sorted(score(trained("direct", 4, 3500, seed=s, **kw), test) for s in (1, 2, 3))
    print(f"direct, lr {lr:g}: lowest {low:.3f}  median {mid:.3f}  highest {high:.3f}")
