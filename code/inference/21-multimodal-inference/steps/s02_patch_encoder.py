import time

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


if __name__ == "__main__":
    encoder = Encoder().eval()
    print(f"{sum(p.numel() for p in encoder.parameters()):,} parameters, untrained")
    for side in (224, 448, 672, 896):
        n, ms = encode_ms(encoder, side)
        print(f"{side:4} x {side:<4}: {n:5,} image tokens in {ms:7.1f} ms")
