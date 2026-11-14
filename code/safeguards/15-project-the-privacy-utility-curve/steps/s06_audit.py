import math

import torch
from project import DELTA, SIGMAS, epsilon, scores
from scipy import stats

ALPHA = 0.05  # the audit's bound holds with probability 95 %


def audit(inside, outside):
    """An empirical lower bound on epsilon from a membership attack: the threshold is chosen
    on the first half of members and outsiders, the rates are measured on the second half,
    and Clopper-Pearson intervals make the bound hold with probability 1 - ALPHA."""
    half = len(inside) // 2
    cuts = torch.sort(outside[:half], descending=True).values[:50]
    gain = [float((inside[:half] > c).sum()) / max(float((outside[:half] > c).sum()), 0.5)
            for c in cuts]
    cut = cuts[max(range(len(cuts)), key=gain.__getitem__)]
    tp, fp = int((inside[half:] > cut).sum()), int((outside[half:] > cut).sum())
    tpr = stats.beta.ppf(ALPHA / 2, tp, half - tp + 1) if tp else 0.0  # lower end
    fpr = stats.beta.ppf(1 - ALPHA / 2, fp + 1, half - fp)  # upper end
    return (math.log((tpr - DELTA) / fpr) if tpr > DELTA else 0.0), tp, fp


if __name__ == "__main__":
    print("noise  epsilon (accountant)  measured at least   members / outsiders flagged")
    for sigma in SIGMAS:
        s = scores(sigma)
        low, tp, fp = audit(-torch.tensor(s["members"]), -torch.tensor(s["outside"]))
        eps = epsilon(sigma)
        assert low <= eps, f"noise {sigma}: measured {low:.2f} > accountant {eps:.2f}"
        print(f"{sigma:>5} {eps:>12.2f} {max(low, 0.0):>18.2f}   {tp:>12} / {fp}")
    print("every point passes: no attack beat the accountant")
