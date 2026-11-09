"""Exercise 6: transfer the stem and the first two stages only; the last stage starts afresh."""
import torch
from lab.nets import small_resnet
from tl_steps import setup

names = setup()
pretrained, train, x, y = (names[k] for k in ("pretrained", "train", "x", "y"))
for kept, label in ((6, "all three stages"), (5, "stem and two stages"), (4, "stem and one stage"),
                    (0, "nothing")):
    torch.manual_seed(0)
    model, fresh = pretrained(), small_resnet(1, num_classes=5)
    for i in range(kept, 6):
        model[i] = fresh[i]  # random weights from here up
    groups = [{"params": model[:kept].parameters(), "lr": 1e-4},  # transferred: small steps
              {"params": model[kept:-1].parameters(), "lr": 1e-3},  # fresh layers: scratch's rate
              {"params": model[-1].parameters(), "lr": 1e-2}]  # the head, as in s07
    print(f"transferred: {label:20s} -> {train(model, torch.optim.Adam(groups), x, y):.3f}")
