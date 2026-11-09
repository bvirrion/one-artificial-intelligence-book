"""Exercise 4: open only the last stage, then the last two, then everything, at the rates of s07."""
import torch
from tl_steps import setup

names = setup()
pretrained, train, moved, x, y = (names[k] for k in ("pretrained", "train", "moved", "x", "y"))
for first, label in ((5, "the last stage"), (4, "the last two stages"), (0, "everything")):
    torch.manual_seed(0)
    model = pretrained()
    frozen, opened = model[:first], model[first:-1]
    frozen.requires_grad_(False)
    groups = [{"params": model[-1].parameters(), "lr": 1e-2}, {"params": opened.parameters(), "lr": 1e-4}]
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    score = train(model, torch.optim.Adam(groups), x, y, frozen=frozen if first else None)
    print(f"{label:20s} open ({trainable:5d} parameters train): {score:.3f}")
