import math

import torch
from s03_digits import TEST, TRAIN, digits_model, masked_loss


def bound_bits(model, x, g, repeats=50, loss=masked_loss):
    """The bound in bits per dimension: the loss averaged over `repeats` draws of the time
    and the mask for each example, with its standard error."""
    with torch.no_grad():
        values = torch.stack([loss(model, x, g) for _ in range(repeats)]) / math.log(2)
    return float(values.mean()), float(values.std() / repeats ** 0.5)


if __name__ == "__main__":
    model, _ = digits_model()
    g = torch.Generator().manual_seed(2)
    for name, x in (("train", TRAIN), ("test", TEST)):
        mean, se = bound_bits(model, x, g)
        print(f"{name} digits: bound {mean:.3f} +- {se:.3f} bits per pixel")
