"""The detector of ch. 2, rebuilt in smalldet.py with smaller anchors (sides 6, 10 and 18)
and trained for 10,000 steps on 20,000 scenes of all 16 cells (once, then read from the
cache)."""
from smalldet import trained

model = trained()
print(f"{sum(p.numel() for p in model.parameters()):,} weights;"
      f" trained in {model.seconds / 60:.1f} min on the laptop")
for step, value in model.history:
    print(f"step {step:5d}  loss {value:.3f}")
