"""Exercise 6: a mask that forgets to hide the row below, in the first layer only."""
import _path  # noqa: F401
import torch
from s01_sequence import digits
from s04_network import PixelCNN
from s05_train import nll_bits, train
from s07_test import dependencies, raster_violations

tr, _, te, _ = digits()
mutant = PixelCNN()
mutant.first.mask[2] = 1  # the bug: row k//2 + 1 kept
print("violations:", len(raster_violations(dependencies(mutant))))
mutant = PixelCNN()
mutant.first.mask[2] = 1
train(mutant, tr)
with torch.no_grad():
    print(f"mutant: train {nll_bits(mutant, tr):.3f}, test {nll_bits(mutant, te):.3f}")
