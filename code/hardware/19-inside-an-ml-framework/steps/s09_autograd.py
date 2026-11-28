"""s06's operator learns its derivative: register_autograd gives a function that saves what
the backward needs and the backward itself; gradcheck compares it with finite differences."""
import textwrap

import torch
from s06_custom_op import bias_gelu

C = 0.7978845608


def save(ctx, inputs, output):
    x, bias = inputs
    ctx.save_for_backward(x + bias)


def backward(ctx, grad):
    (a,) = ctx.saved_tensors
    t = torch.tanh(C * (a + 0.044715 * a**3))
    d = 0.5 * (1 + t) + 0.5 * a * (1 - t**2) * C * (1 + 3 * 0.044715 * a**2)
    g = grad * d
    return g, g.sum(dim=tuple(range(g.dim() - 1)))      # bias was broadcast over the rows


x = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
bias = torch.ones(8, dtype=torch.float64, requires_grad=True)
try:
    torch.ops.hw.bias_gelu(x, bias).sum().backward()
except RuntimeError as error:
    print(textwrap.fill(f"before: RuntimeError: {str(error).splitlines()[0]}", 84))
bias_gelu.register_autograd(backward, setup_context=save)
print(f"after: gradcheck {torch.autograd.gradcheck(torch.ops.hw.bias_gelu, (x, bias))}")
