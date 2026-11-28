"""s10's operator, which mutates its input but says it does not, inside a compiled function
that reads the input afterwards: eager against compiled, with the lie and without it."""
import common  # noqa: F401
import torch


@torch.library.custom_op("hw::scale_lying", mutates_args=())
def scale_lying(x: torch.Tensor, s: float) -> torch.Tensor:
    x.mul_(s)
    return x.clone()


@torch.library.custom_op("hw::scale_honest", mutates_args=("x",))
def scale_honest(x: torch.Tensor, s: float) -> torch.Tensor:
    x.mul_(s)
    return x.clone()


for op in (scale_lying, scale_honest):
    op.register_fake(lambda x, s: torch.empty_like(x))

    def f(x, op=op):
        before = x * 1                     # read x, then let the operator scale it
        y = op(x, 2.0)
        return before + y + x

    eager = f(torch.arange(4.0))
    compiled = torch.compile(f, fullgraph=True)(torch.arange(4.0))
    print(f"{op._name:16s} eager {eager.tolist()}, compiled {compiled.tolist()}")
