import torch
from lab.diffusion import ddpm_sample, diffusion_loss, linear_schedule
from lab.diffusion import q_sample as lab_q_sample
from s01_forward import RING, T
from s02_closed_form import ALPHA_BAR, q_sample
from s06_train import loss, trained
from s07_sample import report

if __name__ == "__main__":
    S, model, g = linear_schedule(T), trained(), torch.Generator().manual_seed(3)
    print("largest gap in alpha_bar:", f"{(S.alpha_bar - ALPHA_BAR).abs().max():.1e}")
    x0, k = RING.sample(1000, g).double(), torch.randint(1, T + 1, (1000,), generator=g)
    noise = torch.randn(1000, 2, generator=g, dtype=torch.float64)
    gap = (lab_q_sample(S, x0, k, noise) - q_sample(x0, k, noise)).abs().max()
    print("largest gap in q_sample:", f"{gap:.1e}")
    with torch.no_grad():
        ours = loss(model, x0, torch.Generator().manual_seed(4))
        theirs = diffusion_loss(model, S, x0, torch.Generator().manual_seed(4))
    print(f"loss: ours {ours:.4f} (summed over 2 axes), lab {theirs:.4f} (averaged)")
    x = ddpm_sample(model, S, (4000, 2), torch.Generator().manual_seed(1))
    print("lab ddpm_sample:", report(x))
