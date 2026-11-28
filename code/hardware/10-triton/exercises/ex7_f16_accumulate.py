"""The float16-accumulator mutant of s12 against the float32 kernel, for a 32 x 32 product with
K from 32 to 2,048: the relative error of each against torch in float64. Interpreted."""
import common  # noqa: F401
import torch
from mutants import matmul_bug
from s07_matmul import matmul

g = torch.Generator().manual_seed(0)
for K in (32, 128, 512, 2048):
    a, b = torch.randn(32, K, generator=g), torch.randn(K, 32, generator=g)
    exact = a.double() @ b.double()
    for name, c in (("float32", matmul(a, b)), ("float16", matmul_bug(a, b, f16=True))):
        err = ((c.double() - exact).norm() / exact.norm()).item()
        print(f"K {K:5d}, {name} accumulator: relative error {err:.1e}")
