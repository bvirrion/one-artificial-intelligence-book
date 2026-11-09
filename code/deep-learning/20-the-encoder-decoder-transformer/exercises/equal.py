"""Exercise 7: greedy decoding is right exactly when every teacher-forced top score is right."""
import torch
from tf_steps import sweep, trained

names = sweep()
PAD, test = names["PAD"], names["test"]
for steps in (150, 250, 300):
    model, _ = trained(names, steps=steps)
    source, target = test
    real = target[:, 1:] != PAD
    with torch.no_grad():
        forced = (model(source, target[:, :-1]).argmax(-1) == target[:, 1:]) | ~real
        free = (names["greedy"](model, source)[:, 1:] == target[:, 1:]) | ~real
    a, b = forced.all(1), free.all(1)
    print(f"after {steps} steps: every forced top score right {a.float().mean():.3f},"
          f" right running free {b.float().mean():.3f}, sentences where they differ {(a != b).sum().item()}")
