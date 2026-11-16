import math

import torch
from s05_train import fashion
from s06_collapse import usage
from s11_prior import code_grids, trained_prior

if __name__ == "__main__":
    model, prior = trained_prior()
    _, vx = fashion()
    error, used, perplexity = usage(model, vx)
    with torch.no_grad():
        prior_bits = prior.bits(code_grids(model, vx)).item()
    rows = [("784 pixels of 8 bits", 784 * 8),
            ("49 codes of 9 bits (512 codes)", 49 * math.log2(512)),
            (f"49 codes at the usage perplexity {perplexity:.0f}", 49 * math.log2(perplexity)),
            ("49 codes under the PixelCNN prior", 49 * prior_bits)]
    for name, bits in rows:
        print(f"{name:40s} {bits:7.0f} bits per image")
    print(f"the codes rebuild the image to a mean squared error of {error:.4f}, not exactly")
