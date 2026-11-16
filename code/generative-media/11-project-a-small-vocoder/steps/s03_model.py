"""The parts, all from lab.vocoder: the generator of chapter 10 and the five period
discriminators, with the weights that worked there."""
import torch
from lab import vocoder

WEIGHTS = {"adversarial": 0.1, "feature matching": 0.2}  # chapter 10: a tenth of HiFi-GAN's
STFT_STEPS, GAN_STEPS = 4000, 3000  # the STFT loss alone first, then the GAN losses as well
LR, BETAS = 1e-3, (0.8, 0.99)


def parts():
    torch.manual_seed(0)
    return vocoder.Generator(), vocoder.MultiPeriodDiscriminator()


if __name__ == "__main__":
    gen, disc = parts()
    count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    print(f"generator: {count(gen):,} parameters; discriminators: {count(disc):,}")
    for d in disc.discriminators:
        print(f"  period {d.period:2d}: {count(d):,} parameters")
    with torch.no_grad():
        y = gen(torch.zeros(1, vocoder.N_MELS, 100))
        outs = disc(y)
    print(f"100 frames -> {y.shape[-1]:,} samples; discriminator outputs per period:"
          f" {[o.shape[1] for o, _ in outs]}")
    print(f"schedule: {STFT_STEPS:,} steps of the STFT loss, then {GAN_STEPS:,}"
          f" with the GAN losses"
          f" at weights {WEIGHTS['adversarial']} and {WEIGHTS['feature matching']}")
