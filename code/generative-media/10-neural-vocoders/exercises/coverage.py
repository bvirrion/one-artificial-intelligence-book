"""Exercise 4: how many kernel taps reach each output position of a transposed convolution, for
the kernels of lab.vocoder (twice the stride) and of s08 (12, 7 and 6 for strides 8, 5 and 4).
The counts repeat with the stride; uneven counts are the checkerboard."""
import torch
from lab import vocoder

for strides, kernels in (((8, 5, 4), (16, 10, 8)), ((8, 5, 4), (12, 7, 6))):
    for s, k in zip(strides, kernels, strict=True):
        pad, extra = vocoder._padding(k, s)
        conv = torch.nn.ConvTranspose1d(1, 1, k, stride=s, padding=pad, output_padding=extra,
                                        bias=False)
        torch.nn.init.ones_(conv.weight)
        with torch.no_grad():
            taps = conv(torch.ones(1, 1, 20))[0, 0, 2 * s:3 * s]  # one period, away from the ends
        print(f"stride {s}, kernel {k:2d}: taps per output position "
              f"{' '.join(str(int(t)) for t in taps)}")
