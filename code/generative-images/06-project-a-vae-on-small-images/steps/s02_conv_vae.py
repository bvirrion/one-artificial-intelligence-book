import torch
from lab.images import load_fashion
from lab.vae import ConvVAE, elbo_terms

model = ConvVAE(in_channels=1, latent_channels=4, width=16, likelihood="bernoulli")
x = load_fashion()[2][:8]
mean, logvar = model.encode(x)
print("image", tuple(x.shape), "-> latent mean and log-variance", tuple(mean.shape))
print("latent numbers per image:", mean[0].numel(), " pixels:", x[0].numel())
print("decoder output", tuple(model.decode(mean).shape))
print("parameters: encoder", sum(p.numel() for p in model.encoder.parameters()),
      " decoder", sum(p.numel() for p in model.decoder.parameters()))
terms = elbo_terms(model, x, torch.Generator().manual_seed(0))
print(f"untrained, nats per image: reconstruction {terms['rec']:.1f}, KL {terms['kl']:.2f}")
