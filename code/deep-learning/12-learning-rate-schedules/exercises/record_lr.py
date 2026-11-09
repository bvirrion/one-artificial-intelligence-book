"""Record the learning rate each optimizer step actually uses, with a step pre-hook, and check it against the plan."""
import warnings

import torch
from lab.schedules import warmup_cosine
from torch import nn

warnings.simplefilter("ignore")


def used_rates(scheduler_first):
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: warmup_cosine(step, 100, 10, 1.0))
    used = []
    opt.register_step_pre_hook(lambda optimizer, args, kwargs: used.append(optimizer.param_groups[0]["lr"]))
    for _ in range(100):
        model(torch.randn(8, 4)).sum().backward()
        if scheduler_first:
            scheduler.step()
        opt.step()
        if not scheduler_first:
            scheduler.step()
    return used


plan = [warmup_cosine(step, 100, 10, 0.1) for step in range(100)]
for scheduler_first in (False, True):
    used = used_rates(scheduler_first)
    worst = max(abs(a - b) for a, b in zip(used, plan, strict=True))
    print(f"scheduler first: {scheduler_first!s:5}  first three used {used[0]:.3f} {used[1]:.3f} {used[2]:.3f}"
          f"  largest gap to the plan {worst:.4f}  test {'passes' if worst < 1e-9 else 'FAILS'}")
