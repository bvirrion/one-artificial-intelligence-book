import torch


@torch.no_grad()
def ema_update(ema, model, decay=0.999):
    """Exponential moving average of the weights, for evaluation."""
    for e, p in zip(ema.parameters(), model.parameters(), strict=True):
        e.copy_(decay * e + (1 - decay) * p)  # mostly the old average, a little new
