"""Causal convolutions of width 2, dilations doubling from 1 to 512: how far back they see."""
from lab import audio

dilations = [2 ** i for i in range(10)]
field = 1
print("layer  dilation  receptive field (samples)")
for layer, d in enumerate(dilations, start=1):
    field += d  # a width-2 convolution with dilation d reaches d samples further back
    print(f"{layer:5d}  {d:8d}  {field:25d}")
print(f"{field} samples = {1000 * field / audio.SR:.0f} ms at {audio.SR} Hz")
print(f"undilated width-2 layers for the same field: {field - 1}")
print(f"three stacks of these 10 layers: {3 * (field - 1) + 1} samples, "
      f"{1000 * (3 * (field - 1) + 1) / audio.SR:.0f} ms")
