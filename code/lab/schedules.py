"""Learning-rate schedules, as built in Book 3 ch. 12."""
import math


def warmup_cosine(step, total_steps, warmup_steps, lr, min_lr=0.0):
    """The learning rate at `step`, counted from 0: a linear rise to lr, then a cosine fall to min_lr at total_steps."""
    if step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_lr + (lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
