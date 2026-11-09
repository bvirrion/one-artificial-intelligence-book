"""Exercise 1: the spacing of float32 numbers near a logit, and the floor of s02 counted in them."""
import torch

for x in (1.0, 2.0, 16.0, 14.6):
    t = torch.tensor(x, dtype=torch.float32)
    ulp = (torch.nextafter(t, torch.tensor(float("inf"))) - t).item()
    print(f"float32 near {x:5}: neighbours {ulp:.3e} apart")
print(f"machine epsilon: {torch.finfo(torch.float32).eps:.3e}; float16: {torch.finfo(torch.float16).eps:.3e}")
spacing16 = 2.0 ** (4 - 23)
print(f"s02's floor 1.3e-05 at logits up to 16: {1.3e-05 / spacing16:.1f} spacings")
print(f"a tolerance of 1e-4 at logits up to 16: {1e-4 / spacing16:.0f} spacings")
