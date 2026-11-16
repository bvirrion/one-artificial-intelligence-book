import torch
from lab.genzoo import fashion_classifier
from s01_two_models import model_a, model_b
from scipy.stats import binom


def rater(x, y, generator, noise=0.15):
    """A seeded STAND-IN for a human rater: prefers the image the classifier is surer of,
    with noise. True when it prefers x. Not a model of human judgement."""
    net = fashion_classifier()
    sure = [net.probs(z).amax(1) for z in (x, y)]
    return sure[0] - sure[1] + noise * torch.randn(len(x), generator=generator) > 0


def power(p, trials, alpha=0.05):
    """The chance a two-sided binomial test at level alpha rejects 'no preference' when the
    rater prefers model A with probability p."""
    k = torch.arange(trials + 1).numpy()
    null = binom.pmf(k, trials, 0.5)
    reject = [null[null <= null[i]].sum() <= alpha for i in k]  # the exact test's region
    return float(binom.pmf(k, trials, p)[reject].sum())


if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    p = float(rater(model_a(5000, seed=1), model_b(5000, seed=2), g).float().mean())
    print(f"the stand-in rater prefers model A in {p:.3f} of 5,000 pairs")
    for trials in (50, 100, 200, 400, 800, 1600):
        print(f"{trials:5} trials: power {power(p, trials):.3f}")
