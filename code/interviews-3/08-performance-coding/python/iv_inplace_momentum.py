import torch


@torch.no_grad()
def sgd_momentum_(params, grads, bufs, lr, mu, wd=0.0):
    """One SGD step with momentum and weight decay, in place: no tensor is
    allocated, so the step's memory is the parameters, gradients and buffers
    that already exist. buf = mu buf + (g + wd p); p -= lr buf."""
    for p, g, b in zip(params, grads, bufs, strict=True):
        b.mul_(mu).add_(g)
        if wd:
            b.add_(p, alpha=wd)
        p.add_(b, alpha=-lr)
