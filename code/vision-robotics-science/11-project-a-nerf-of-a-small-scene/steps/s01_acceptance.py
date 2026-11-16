"""The acceptance test, written before the first run: the bar, the time budget, the frozen
held-out camera, and the test applied to a field that has not been trained."""
import torch
from acceptance import BAR, BUDGET, FROZEN, check, digest
from roomnerf import Field, held_out

print(f"bar: {BAR:.0f} dB on the held-out view from above; budget: {BUDGET / 60:.0f} min")
print(f"held-out camera digest {digest(held_out()['above'])}, frozen as {FROZEN}")
torch.manual_seed(0)
score, passed = check(Field().eval(), 0.0)
print(f"untrained field: {score:.1f} dB after 0 s: {'PASS' if passed else 'FAIL'}")
