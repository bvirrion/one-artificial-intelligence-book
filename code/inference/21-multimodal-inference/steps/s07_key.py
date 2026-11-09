import hashlib
import time

import numpy as np
import torch
from torch import nn

torch.manual_seed(21)
torch.set_num_threads(1)


class Encoder(nn.Module):  # the shape of a vision transformer, untrained: for time only
    def __init__(self, patch=16, d=192, blocks=6, heads=3):
        super().__init__()
        self.patch = nn.Conv2d(3, d, kernel_size=patch, stride=patch)  # one vector a patch
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, blocks, enable_nested_tensor=False)
        self.out = nn.Linear(d, 128)  # into the decoder's width, BASE's 128

    def forward(self, image):  # (batch, 3, H, W) -> (batch, H W / patch^2, 128)
        x = self.patch(image).flatten(2).transpose(1, 2)
        return self.out(self.blocks(x))


def encode_ms(encoder, side, repeats=5):  # the median time to encode one image
    image, times = torch.rand(1, 3, side, side), []
    with torch.no_grad():
        for _ in range(repeats + 1):
            start = time.perf_counter()
            tokens = encoder(image)
            times.append(1000 * (time.perf_counter() - start))
    return tokens.shape[1], sorted(times[1:])[repeats // 2]


def exact_key(image):  # the bytes as they arrived
    return hashlib.sha256(image.tobytes()).hexdigest()[:12]


def thumb_key(image):  # meant to match a re-saved copy: an 8 x 8 thumbnail in 16 levels
    small = image.reshape(8, 56, 8, 56, 3).mean(axis=(1, 3))
    return hashlib.sha256((small // 16).astype(np.uint8).tobytes()).hexdigest()[:12]


if __name__ == "__main__":
    rng = np.random.default_rng(21)
    ramp = np.linspace(40, 200, 448)
    a = (ramp[:, None, None] + rng.normal(0, 3, (448, 448, 3))).clip(0, 255).astype(np.uint8)
    resaved = (a.astype(int) + rng.integers(-1, 2, a.shape)).clip(0, 255).astype(np.uint8)
    b = a.copy()
    b[205:215, 300:306] = 0  # the same chart with one figure changed: 60 pixels
    for name, image in (("a", a), ("a re-saved", resaved), ("b", b)):
        print(f"{name:10}: exact key {exact_key(image)}, thumbnail key {thumb_key(image)}")
    encoder, cache = Encoder().eval(), {}
    with torch.no_grad():
        for name, image in (("a", a), ("b", b)):
            pixels = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1)[None] / 255
            out = encoder(pixels)
            served = cache.setdefault(thumb_key(image), out)  # a hit serves the stored output
            gap = float((served - out).abs().max())
            print(f"{name}: served its own output {served is out}; largest gap {gap:.3f}")
