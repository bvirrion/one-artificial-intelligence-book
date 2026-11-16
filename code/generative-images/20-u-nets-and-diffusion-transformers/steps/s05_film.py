import torch
import torch.nn.functional as F
from s02_down_up import CH18  # noqa: F401  (puts chapter 18 on the path)
from s08_fix import fixed  # chapter 18: the pixel U-Net, 6,000 steps

if __name__ == "__main__":
    model = fixed()[0]
    block = model.down[0]  # the first residual block, 16 channels
    print(block.film)
    print("   t   mean |scale|  mean |shift|  scale range")
    for t in (0.03, 0.25, 0.5, 0.75, 0.97):
        with torch.no_grad():
            e = model.embed(torch.tensor([t]))
            scale, shift = block.film(F.silu(e)).chunk(2, dim=1)
        print(f"{t:5.2f}  {scale.abs().mean():12.3f}  {shift.abs().mean():12.3f}"
              f"  {scale.min():+.2f} to {scale.max():+.2f}")
