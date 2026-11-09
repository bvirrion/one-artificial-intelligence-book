"""Exercise 5: the learning rate annealed over the rollouts of a 150,000-step budget, in a 300,000-step run."""
from _load import load

edits = [("LR * (1 - i / rollouts)", "LR * max(0.0, 1 - i / 146)")]  # 146 rollouts: the old budget's
ns = load("s05_scale.py", edits)
for seed in range(3):  # the right code's seeds 0 to 2 are in the acceptance run
    agent, dashboard = ns["train"](seed)
    curve = " ".join(f"{row['greedy']:.0f}" for row in dashboard)
    print(f"keyed to 146, seed {seed}: greedy {ns['greedy_return'](agent, seed, 100):6.1f}; during training {curve}")
