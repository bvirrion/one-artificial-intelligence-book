"""Exercise 5: re-estimate batch norm's statistics on target images on purpose, then train the head frozen."""
import torch
from tl_steps import setup

names = setup()
pretrained, train, target_task, report = (names[k] for k in ("pretrained", "train", "target_task", "report"))
x, y = names["x"], names["y"]
unlabelled = target_task(report["mean"], report["std"])[0]  # all 30,000 target images, labels unused
for label, images in (("the source, kept", None), ("the 1,000 labelled", x), ("all 30,000", unlabelled)):
    torch.manual_seed(0)
    model = pretrained()
    if images is not None:
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.reset_running_stats()
                m.momentum = None  # a plain average over every batch, not a moving one
        model.train()
        with torch.no_grad():
            for chunk in images.split(500):
                model(chunk)
    model[:-1].requires_grad_(False)
    score = train(model, torch.optim.Adam(model[-1].parameters(), lr=0.1), x, y, frozen=model[:-1])
    print(f"batch-norm statistics from {label:18s}: head trained frozen, {score:.3f}")
