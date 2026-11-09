import torch
from torch.autograd import Function, gradcheck


class Square(Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * x

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        return 2 * x * g


class StraightThrough(Function):
    @staticmethod
    def forward(ctx, x):
        return x.round()

    @staticmethod
    def backward(ctx, g):
        return g


x = torch.tensor([0.3, 1.7, -2.2], dtype=torch.float64, requires_grad=True)
print("gradcheck Square:", gradcheck(Square.apply, (x,)))
print("gradcheck StraightThrough:", gradcheck(StraightThrough.apply, (x,), raise_exception=False))
y = StraightThrough.apply(x)
y.sum().backward()
print("round", y.tolist(), " grad", x.grad.tolist())
x = torch.tensor([0.3], requires_grad=True)
print("true grad of round:", torch.autograd.grad(x.round().sum(), x)[0].tolist())
target, s = torch.tensor(2.0), torch.tensor(0.1, requires_grad=True)
for _ in range(40):
    loss = (StraightThrough.apply(s) - target) ** 2
    loss.backward()
    s = (s - 0.05 * s.grad).detach().requires_grad_(True)
print("training through the rounding: s", round(s.item(), 3), " loss", loss.item())
