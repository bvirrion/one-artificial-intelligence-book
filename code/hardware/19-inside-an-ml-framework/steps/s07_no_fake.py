"""torch.compile over a function that calls s06's operator, which has no fake
implementation: the compiler cannot learn the shape of its output without running it."""
import re
import textwrap

import torch
from s06_custom_op import bias_gelu  # noqa: F401  (registers hw::bias_gelu)


def block(x, bias):
    return torch.ops.hw.bias_gelu(x, bias) * 2


x, bias = torch.randn(4, 8), torch.ones(8)
try:
    torch.compile(block, fullgraph=True)(x, bias)
except Exception as error:                      # the message is long; print its root cause
    print(f"{type(error).__module__}.{type(error).__name__}")
    cause = re.search(r"got RuntimeError\('(.*?)'\)", str(error), re.S).group(1)
    print(textwrap.fill(cause, 84))
    raise SystemExit(1) from None
