"""Exercise 2: one 3x3 convolution from 16 maps of 28x28 to 16 maps, against a dense layer between the same sizes."""
from torch import nn

conv = nn.Conv2d(16, 16, kernel_size=3, padding=1)
size = 16 * 28 * 28
conv_count = sum(p.numel() for p in conv.parameters())
dense_count = size * size + size
print(f"convolution {conv_count} parameters; dense {dense_count:,} parameters; ratio {dense_count / conv_count:,.0f}")
print(f"multiply-adds per image: convolution {16 * 16 * 9 * 28 * 28:,}, dense {size * size:,}")
