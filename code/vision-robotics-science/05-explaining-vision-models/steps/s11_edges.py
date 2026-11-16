"""What the surviving maps show: rank correlation of each method's maps with the edges of
the image (Sobel gradient magnitude), for the trained network and the fully re-initialised
one."""
import numpy as np
import torch
from explain import METHODS, data, randomised, rank, summary, trained
from scipy import ndimage

model = trained()
_, _, vx, _ = data()
x = vx[:100]
c = model(x).argmax(1)
im = x.numpy()
edges = torch.tensor(np.hypot(ndimage.sobel(im, -1), ndimage.sobel(im, -2)))
for name, method in METHODS.items():
    ours, chance = (summary(rank(method(m, x, c), edges))
                    for m in (model, randomised(model, 3)))
    print(f"{name:>13}: rank correlation with the edges: trained {ours},"
          f" random {chance}")
