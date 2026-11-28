import torch


class LogSumExp(torch.autograd.Function):
    """log sum exp over the last axis; saves only its output and input."""

    @staticmethod
    def forward(ctx, x):
        m = x.amax(-1, keepdim=True)
        out = m.squeeze(-1) + (x - m).exp().sum(-1).log()
        ctx.save_for_backward(x, out)
        return out

    @staticmethod
    def backward(ctx, g):
        x, out = ctx.saved_tensors
        return g.unsqueeze(-1) * (x - out.unsqueeze(-1)).exp()  # g * softmax(x)


class RoundSTE(torch.autograd.Function):
    """Rounding forward; the gradient passes straight through inside [lo, hi]
    and is cut outside it."""

    @staticmethod
    def forward(ctx, x, lo, hi):
        ctx.save_for_backward((x >= lo) & (x <= hi))
        return x.round().clamp(lo, hi)

    @staticmethod
    def backward(ctx, g):
        (inside,) = ctx.saved_tensors
        return g * inside, None, None  # one gradient per input of forward
