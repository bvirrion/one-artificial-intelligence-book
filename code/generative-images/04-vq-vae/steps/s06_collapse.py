import torch
from s05_train import fashion, trained
from torch.nn import functional as F


def counts(model, x):
    """How often each code is chosen on the images x."""
    with torch.no_grad():
        idx = model(x)[1]
    return torch.bincount(idx.flatten(), minlength=len(model.codebook))


def usage(model, x):
    """Test error, codes used, and the perplexity of the code counts."""
    with torch.no_grad():
        error = F.mse_loss(model(x)[0], x).item()
    p = counts(model, x).float()
    p = p[p > 0] / p.sum()
    return error, len(p), torch.exp(-(p * p.log()).sum()).item()


if __name__ == "__main__":
    model, _ = trained()
    x = fashion()[1]
    error, used, perplexity = usage(model, x)
    print(f"test error {error:.4f}; codes used {used} of 512; perplexity {perplexity:.1f}")
    c = counts(model, x).sort(descending=True).values
    share = c.cumsum(0).float() / c.sum()
    for top in (1, 5, 10, 20):
        print(f"the {top:2d} most used codes take {share[top - 1]:.1%} of the {c.sum()} choices")
    print("codes needed for 90 %:", int((share < 0.9).sum()) + 1)
