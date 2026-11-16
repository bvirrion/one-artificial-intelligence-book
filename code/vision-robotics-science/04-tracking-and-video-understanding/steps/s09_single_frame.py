"""Action recognition, the baseline: is the ball moving left or right? A small CNN sees only
the middle frame of each clip (trained once, then read from the cache)."""
from actions import accuracy, data, trained

(_, y, dark), (vx, vy, vdark) = data()
print(f"training clips: {len(y)}, moving right {y.mean():.2f};"
      f" background agrees with the direction in {((y == 0) == dark).mean():.2f}")
model = trained("frame")
for step, loss, acc in model.history:
    print(f"step {step:4d}  loss {loss:.3f}  held-out accuracy {acc:.3f}")
print(f"held-out clips: {len(vy)}; accuracy {accuracy(model, vx, vy):.3f}")
