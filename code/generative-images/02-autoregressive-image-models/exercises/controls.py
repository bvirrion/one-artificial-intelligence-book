"""Exercise 4: two controls: column order, and a plain stack as large as the gated one."""
import _path  # noqa: F401
import torch
from s01_sequence import digits
from s04_network import PixelCNN
from s05_train import nll_bits, train

tr, _, te, _ = digits()
runs = (("raster order, width 32", 32, lambda x: x),
        ("column order, width 32", 32, lambda x: x.transpose(2, 3)),
        ("raster order, width 48", 48, lambda x: x))
for name, width, t in runs:
    model = train(PixelCNN(width=width), t(tr))
    params = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        train_bits, test_bits = nll_bits(model, t(tr)), nll_bits(model, t(te))
    print(f"{name}: {params} parameters, train {train_bits:.3f}, test {test_bits:.3f}")
