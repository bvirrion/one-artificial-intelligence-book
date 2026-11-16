"""Behavioural cloning by regression: the CNN and a two-layer head trained to the mean
squared error of the demonstrated velocity, 3,000 steps (cached), then tested on 50 starts."""
from policies import trained
from rollout import evaluate

policy = trained("regress", steps=3000)
run = evaluate(policy, range(1000, 1050))
print(f"training loss {policy.final_loss:.4f}; success {run.success.mean():.0%}, "
      f"hit the obstacle {run.hit.mean():.0%}")
