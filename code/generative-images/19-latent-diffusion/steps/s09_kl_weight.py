import sys

from lab.genzoo import fashion_vae
from lab.images import load_fashion
from s02_first_stage import BETA, decode, encode, latents
from s04_unscaled import judge, latent_model, line
from s05_scale import scaled

BETAS = (0.0, BETA, 0.01)


def model_for(beta):
    """A latent model on the first stage of this KL weight, its latents scaled by 1 / std."""
    if beta == BETA:
        return scaled()
    return latent_model(f"latent-beta{beta}", __file__, beta, float(1 / latents(beta).std()))


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    model_for(float(sys.argv[2].removeprefix("latent-beta")))
elif __name__ == "__main__":
    x = load_fashion()[2][:1000]
    for beta in BETAS:
        z, vae = latents(beta), fashion_vae(beta)
        ratio = z.abs().max() / z.std()
        print(f"beta {beta}: latent std {z.std():.3f}, largest |z| / std {ratio:.1f}")
        print(line("  rebuilt test images", judge(decode(vae, encode(vae, x)))))
        samples = model_for(beta)[1]["samples"] / float(1 / z.std())
        print(line("  latent model samples", judge(decode(vae, samples))))
