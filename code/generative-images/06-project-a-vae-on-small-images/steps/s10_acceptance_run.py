import torch
from lab.genzoo import fashion_vae
from s01_acceptance import data, measure, verdict
from s08_ex_post import fitted_prior, mixture_samples

BETA = 0.25


def report(name, scores, only=None):
    """Print the verdict on all four measures, or on the named ones only."""
    kept = {k: v for k, v in scores.items() if only is None or k in only}
    line, passed = verdict(kept)
    print(f"{name}: {'ACCEPT' if passed else 'REJECT'}\n  {line}")


if __name__ == "__main__":
    train, test, reference = data()
    model = fashion_vae(BETA)
    with torch.no_grad():
        rebuilds = model.reconstruct(test)
    samples = mixture_samples(model, fitted_prior(model))
    chosen = measure(rebuilds, test, samples, reference, train)
    report(f"VAE, beta {BETA}, fitted mixture", chosen)
    # the mutant: rebuilds by copying the input, samples by copying training images
    pick = torch.randperm(len(train), generator=torch.Generator().manual_seed(8))[:2000]
    copies = train[pick]
    mutant = measure(test.clone(), test, copies, reference, train)
    report("copying mutant, rebuild test only", mutant, only={"rebuild"})
    report("copying mutant, full test", mutant)
