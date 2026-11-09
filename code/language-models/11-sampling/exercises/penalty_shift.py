"""Exercise 3: the repetition penalty depends on where the logits' zero is."""
import torch
from sampling_kit import penalise

seen = torch.tensor([[1, 2]])
for shift in (0.0, 5.0):
    logits = torch.tensor([[3.0, 1.0, -1.0]]) + shift
    before = " ".join(f"{p:.3f}" for p in logits.softmax(dim=-1)[0].tolist())
    after = " ".join(f"{p:.3f}" for p in penalise(logits, seen, 1.2).softmax(dim=-1)[0].tolist())
    print(f"shift {shift:+.0f}: before {before}  after {after}")
