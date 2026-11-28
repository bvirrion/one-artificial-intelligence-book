import math


def lr_at(step, peak, warmup, total, floor=0.0):
    """Linear warmup to `peak` over `warmup` steps, then a cosine down to `floor`
    at step `total`, and `floor` after it. Steps count from 0."""
    if step < warmup:
        return peak * (step + 1) / warmup  # never 0: step 0 already moves
    if step >= total:
        return floor
    progress = (step - warmup) / (total - warmup)  # 0 -> 1; warmup <= step < total
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * progress))
