import torch
from lab.vae import MLPVAE, elbo_terms
from s01_ae_recall import fashion
from s02_encoder_dist import kl_to_standard
from torch.nn import functional as F


def elbo(model, x, generator):
    """(reconstruction nats, KL nats, ELBO) averaged over the batch, for one z per image."""
    mean, logvar = model.encode(x)
    z = mean + (0.5 * logvar).exp() * torch.randn(mean.shape, generator=generator)
    rec = F.binary_cross_entropy_with_logits(model.decode(z), x, reduction="none").sum(1)
    kl = kl_to_standard(mean, logvar).sum(1)
    return rec.mean(), kl.mean(), -(rec + kl).mean()


if __name__ == "__main__":
    _, _, vx, _ = fashion()
    model = MLPVAE(784, 16)
    with torch.no_grad():
        rec, kl, bound = elbo(model, vx, torch.Generator().manual_seed(0))
        lab = elbo_terms(model, vx, torch.Generator().manual_seed(0))
    print("nats per image: reconstruction, KL, ELBO")
    print(f"by hand: {rec:.2f} {kl:.4f} {bound:.2f}")
    print(f"lab.vae: {lab['rec']:.2f} {lab['kl']:.4f} {lab['elbo']:.2f}")
