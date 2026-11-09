"""A run stopped after 3 epochs and resumed: the scheduler rebuilt with and without its saved state."""
import torch
from lab.schedules import warmup_cosine
from torch import nn

model = nn.Linear(4, 2)


def make():
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda step: warmup_cosine(step, 1570, 157, 1.0))


opt, scheduler = make()
for _ in range(471):
    opt.step()
    scheduler.step()
saved, saved_opt = scheduler.state_dict(), opt.state_dict()
print(f"before the stop, step 471: lr {opt.param_groups[0]['lr']:.5f}")
opt, scheduler = make()
print(f"rebuilt, no state loaded:   lr {opt.param_groups[0]['lr']:.5f}")
opt, scheduler = make()
scheduler.load_state_dict(saved)
print(f"rebuilt, state loaded:      lr {opt.param_groups[0]['lr']:.5f}  (last_epoch {scheduler.last_epoch})")
opt.step()
scheduler.step()
print(f"one step later:             lr {opt.param_groups[0]['lr']:.5f}")
opt, scheduler = make()
opt.load_state_dict(saved_opt)
scheduler.load_state_dict(saved)
print(f"both states loaded:         lr {opt.param_groups[0]['lr']:.5f}")
