"""Exercise 5: visual randomisation with a pool of only k random styles, each training picture
drawn in one of them; the locator's error on the 'real' style (a few minutes a k)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import locator  # noqa: E402
import pictures  # noqa: E402

torch.set_num_threads(1)
for k in (1, 10, 100):
    rng = np.random.default_rng(k)
    pool = [pictures.style("random", rng) for _ in range(k)]
    block, ball, hand = pictures.scenes(locator.N, 0)
    images = np.stack([pictures.render(b, o, h, pool[i % k], rng)
                       for i, (b, o, h) in enumerate(zip(block, ball, hand, strict=True))])
    torch.manual_seed(0)
    x, images = torch.as_tensor(block.astype(np.float32)), torch.as_tensor(images)
    net = locator.Locator()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(locator.EPOCHS):
        for batch in torch.randperm(locator.N).split(locator.BATCH):
            loss = ((net(images[batch]) - x[batch]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    print(f"{k:3d} styles: error on real {locator.error_cm(net.eval(), 'real'):.1f} cm")
