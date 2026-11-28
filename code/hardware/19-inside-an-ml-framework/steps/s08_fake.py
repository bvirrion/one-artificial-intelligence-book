"""s06's operator with a fake implementation: given fake tensors, which have a shape, a
dtype and a device but no data, it returns a fake output of the right shape. Compiled
and eager now agree."""
import torch
from s06_custom_op import bias_gelu
from torch._subclasses.fake_tensor import FakeTensorMode


@bias_gelu.register_fake
def _(x, bias):
    torch._check(bias.shape[-1] == x.shape[-1])
    return torch.empty_like(x)


def block(x, bias):
    return torch.ops.hw.bias_gelu(x, bias) * 2


x, bias = torch.randn(4, 8, generator=torch.Generator().manual_seed(0)), torch.ones(8)
with FakeTensorMode() as mode:
    fake = mode.from_tensor(torch.empty(1024, 4096))
    out = torch.ops.hw.bias_gelu(fake, mode.from_tensor(torch.empty(4096)))
    print(f"fake output: {type(out).__name__}, shape {tuple(out.shape)}, no data computed")
compiled = torch.compile(block, fullgraph=True)
print(f"compiled equals eager: {torch.equal(compiled(x, bias), block(x, bias))}")
