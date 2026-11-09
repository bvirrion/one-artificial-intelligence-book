"""Exercise 3: the paper's rate, at its warmup and ours, for two widths."""
from tf_steps import load

paper_rate = load("s09_train", "\ndef token_accuracy")["paper_rate"]
for d, warmup in ((32, 400), (64, 400), (512, 4000)):
    rates = [paper_rate(step, d, warmup) for step in range(20 * warmup)]
    best = max(range(len(rates)), key=rates.__getitem__)
    print(f"d {d:3d}, warmup {warmup:4d}: peak {rates[best]:.5f} after {best + 1} steps;"
          f" at 600 steps {rates[599]:.5f}, at {10 * warmup} {rates[10 * warmup - 1]:.5f}")
