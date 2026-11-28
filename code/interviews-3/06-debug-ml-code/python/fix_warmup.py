import torch


def make_schedule(opt, warmup):
    """Linear warm-up to the base learning rate over `warmup` steps, then constant.
    The training loop calls opt.step() and then sched.step() at every step."""
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
