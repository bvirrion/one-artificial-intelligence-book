"""A custom operator: a bias add and a GELU (tanh form) in one call, with a kernel written
in NumPy. torch.library makes it an operator like ATen's: a schema, a registry entry and
a dispatch key it is registered for."""
import numpy as np
import torch


@torch.library.custom_op("hw::bias_gelu", mutates_args=())
def bias_gelu(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    a = x.numpy() + bias.numpy()
    return torch.from_numpy(0.5 * a * (1 + np.tanh(0.7978845608 * (a + 0.044715 * a**3))))


if __name__ == "__main__":
    x, bias = torch.randn(4, 8, generator=torch.Generator().manual_seed(0)), torch.ones(8)
    y = torch.ops.hw.bias_gelu(x, bias)
    ref = torch.nn.functional.gelu(x + bias, approximate="tanh")
    print(f"schema: {torch.ops.hw.bias_gelu.default._schema}")
    print(f"largest difference from F.gelu(x + bias, tanh form): {(y - ref).abs().max():.1e}")
    entry = torch._C._dispatch_dump("hw::bias_gelu").splitlines()
    print("registered for: " + ", ".join(line.split(":")[0] for line in entry[4:]))
