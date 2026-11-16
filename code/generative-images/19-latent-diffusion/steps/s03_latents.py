import torch
from lab.genzoo import fashion_vae
from lab.images import load_fashion
from lab.vae import latent_scale
from s02_first_stage import BETA, latents

if __name__ == "__main__":
    z = latents()
    print("channel   mean    std  largest |z|")
    for c in range(z.shape[1]):
        zc = z[:, c]
        print(f"{c:7} {zc.mean():6.3f} {zc.std():6.3f} {zc.abs().max():12.2f}")
    print(f"all     {z.mean():6.3f} {z.std():6.3f} {z.abs().max():12.2f}")
    scale = latent_scale(fashion_vae(BETA), load_fashion()[0][:5000])
    print(f"lab.vae.latent_scale on 5,000 images: {scale:.4f};"
          f" 1 / std of all: {1 / z.std():.4f}")
    print(f"log SNR shift if unscaled: 2 log std = {2 * torch.log(z.std()):+.3f}")
