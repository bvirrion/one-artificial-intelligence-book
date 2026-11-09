"""Exercise 1: one row of logits at three temperatures, by the formula."""
import math

logits = [2.0, 1.0, 0.0, -1.0]
for temperature in (0.5, 1.0, 2.0):
    weights = [math.exp(z / temperature) for z in logits]
    probs = [w / sum(weights) for w in weights]
    entropy = -sum(p * math.log(p) for p in probs)
    row = " ".join(f"{p:.3f}" for p in probs)
    print(f"T {temperature}: {row}  entropy {entropy:.3f}  e^H {math.exp(entropy):.2f}")
