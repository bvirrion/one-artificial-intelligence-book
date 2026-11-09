"""Weekend problem: five designs whose output sees a whole 32 x 32 image, 16 channels each.

For each: the receptive field by the formula, the field measured by a gradient, the parameters, the output side,
and the share of the gradient that falls in the central 16 x 16 of the field."""
import torch
from conv_steps import load
from torch import nn

receptive_field = load("s12_receptive_field", '\nprint("by the formula')["receptive_field"]


def stack(specs):
    """specs: [("conv", k, stride, dilation) or ("pool", 2)] -> layers with a ReLU after each convolution."""
    layers, channels = [], 1
    for spec in specs:
        if spec[0] == "pool":
            layers.append(nn.MaxPool2d(spec[1]))
        else:
            _, k, stride, dilation = spec
            pad = dilation * (k - 1) // 2
            layers += [nn.Conv2d(channels, 16, k, stride=stride, padding=pad, dilation=dilation), nn.ReLU()]
            channels = 16
    return nn.Sequential(*layers)


conv = lambda k=3, stride=1, dilation=1: ("conv", k, stride, dilation)  # noqa: E731
DESIGNS = {
    "A plain": [conv()] * 16,
    "B pooled": [conv(), ("pool", 2), conv(), ("pool", 2), conv(), ("pool", 2), conv()],
    "C dilated": [conv(dilation=d) for d in (1, 2, 4, 8, 1)],
    "D strided": [conv(stride=2)] * 5,
}


def as_kernel_stride(specs):
    """The (k, stride) list the formula reads, with a dilated kernel counted as k_eff = d (k - 1) + 1."""
    return [(2, 2) if s[0] == "pool" else (s[3] * (s[1] - 1) + 1, s[2]) for s in specs]


for name, specs in DESIGNS.items():
    torch.manual_seed(0)
    model = stack(specs)
    side = model(torch.zeros(1, 1, 32, 32)).shape[-1]
    x = torch.randn(16, 1, 96, 96, requires_grad=True)  # big enough that no edge cuts the field
    out = model(x)
    out[:, :, out.shape[2] // 2, out.shape[3] // 2].sum().backward()
    reach = x.grad.abs().sum(dim=(0, 1))
    rows, cols = reach.sum(1).nonzero().flatten(), reach.sum(0).nonzero().flatten()
    r0, c0 = (rows[0] + rows[-1]) // 2, (cols[0] + cols[-1]) // 2
    centre = reach[r0 - 8:r0 + 8, c0 - 8:c0 + 8].sum() / reach.sum()
    count = sum(p.numel() for p in model.parameters())
    print(f"{name:10s} formula {receptive_field(as_kernel_stride(specs)):3d}   measured {len(cols):3d}"
          f"   parameters {count:6d}   output side {side:2d}   central 16 x 16 share {centre:.2f}")
dense = nn.Linear(32 * 32, 16)
print(f"E dense    sees all 32 x 32 at once   parameters {sum(p.numel() for p in dense.parameters()):6d}"
      f"   a dense layer to 16 maps of 32 x 32: {32 * 32 * 16 * 32 * 32 + 16 * 32 * 32:,}")
