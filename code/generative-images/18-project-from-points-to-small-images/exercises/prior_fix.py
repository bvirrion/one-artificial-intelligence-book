"""The copied model, unchanged, sampled from the distribution its last step really has:
x_T ~ N(sqrt(ab_T) m, (1 - ab_T) I), with m the mean training image, against N(0, I)."""
import _path  # noqa: F401
import torch
from lab.diffusion import ddpm_sample
from s01_acceptance import reference
from s02_shapes import TARGET
from s04_images import images, pixels
from s05_planted import SCHEDULES

model, _ = images()
s, ref = SCHEDULES["copied, used at 100"], reference()
ab = s.alpha_bar[-1].float()
noise = torch.randn(250, 1, 28, 28, generator=torch.Generator().manual_seed(1))
starts = {"N(0, I)": noise, "matched mean": ab.sqrt() * pixels().mean(0) + (1 - ab).sqrt() * noise}
with torch.no_grad():
    for name, x_T in starts.items():
        x = ddpm_sample(model, s, x_T.shape, torch.Generator().manual_seed(0), target=TARGET,
                        x_T=x_T)
        print(f"{name:13}: mean pixel {((x + 1) / 2).clamp(0, 1).mean():.4f}"
              f" against {ref.mean():.4f}")
