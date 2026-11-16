import torch
from torch import nn


class MaskedConv2d(nn.Conv2d):
    """A convolution whose kernel sees only pixels before the centre in raster order.

    Mask A also hides the centre; mask B keeps it.
    """

    def __init__(self, cin, cout, k, mask_type):
        super().__init__(cin, cout, k, padding=k // 2)
        mask = torch.ones(k, k)
        mask[k // 2, k // 2 + (mask_type == "B"):] = 0  # the centre row, from the centre on
        mask[k // 2 + 1:] = 0  # every row below
        self.register_buffer("mask", mask)

    def forward(self, x):
        return nn.functional.conv2d(x, self.weight * self.mask, self.bias,
                                    padding=self.padding)


if __name__ == "__main__":
    for kind in "AB":
        print(f"mask {kind}:")
        print(MaskedConv2d(1, 1, 3, kind).mask.int())
    print("mask A, 5x5:")
    print(MaskedConv2d(1, 1, 5, "A").mask.int())
