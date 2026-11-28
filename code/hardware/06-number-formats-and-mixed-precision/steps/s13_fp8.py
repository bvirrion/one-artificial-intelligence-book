"""The two float8 formats from their layouts, checked against torch.finfo; then a 256 x 256
product of activations and gradient-sized values, both cast to float8 with and without a scale
per tensor, against float32."""
import torch

LAYOUTS = {"E4M3": (4, 3, 7, torch.float8_e4m3fn), "E5M2": (5, 2, 15, torch.float8_e5m2)}
for name, (e, m, bias, dtype) in LAYOUTS.items():
    top = 2**e - 1 if name == "E4M3" else 2**e - 2  # E4M3 uses the all-ones exponent too
    largest_fraction = (2**m - 2 if name == "E4M3" else 2**m - 1) / 2**m  # S.1111.111 is NaN
    largest = (1 + largest_fraction) * 2.0 ** (top - bias)
    normal, subnormal = 2.0 ** (1 - bias), 2.0 ** (1 - bias - m)
    assert (largest, normal) == (torch.finfo(dtype).max, torch.finfo(dtype).smallest_normal)
    print(f"{name}: max {largest:g}, least normal 2^{1 - bias}, "
          f"least subnormal 2^{1 - bias - m}, epsilon 2^-{m}")

torch.manual_seed(0)
a, g = torch.randn(256, 256), torch.randn(256, 256) * 1e-4  # activations, gradients
exact = a @ g


def cast(t, dtype, scale):  # multiply by the scale, cast, cast back, divide
    return t.mul(scale).to(dtype).float().div(scale)


for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
    top = torch.finfo(dtype).max
    for label, sa, sg in (("no scale", 1.0, 1.0),
                          ("scale per tensor", top / a.abs().max(), top / g.abs().max())):
        error = (cast(a, dtype, sa) @ cast(g, dtype, sg) - exact).norm() / exact.norm()
        zero = (cast(g, dtype, sg) == 0).float().mean()
        print(f"{str(dtype)[6:]:13s} {label:16s}: relative error {error:.4f}, "
              f"gradients to zero {zero:.1%}")
error = (a.bfloat16().float() @ g.bfloat16().float() - exact).norm() / exact.norm()
print(f"{'bfloat16':13s} {'no scale':16s}: relative error {error:.4f}")
