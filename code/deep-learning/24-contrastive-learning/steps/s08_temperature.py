import math

import torch
from s01_views import textures
from s02_matrix import similarities
from s04_train import codes, trained
from s05_probe import probe

if __name__ == "__main__":
    x, _ = textures(500, seed=1)
    off = ~torch.eye(500, dtype=torch.bool)
    print("temperature   InfoNCE, last 25   probe   mean cosine   length of the mean output")
    for t in (0.05, 0.2, 1.0, 5.0):
        f, h, record = trained(temperature=t)
        z = codes(torch.nn.Sequential(f, h), x)
        loss = sum(record["losses"][-25:]) / 25
        cosine, length = similarities(z)[off].mean(), z.mean(0).norm()
        print(f"{t:11}   {loss:16.3f}   {probe(f):.3f}   {cosine:11.3f}   {length:25.1f}")
    print(f"ln(2N - 1) at N = 128: {math.log(255):.3f}")
