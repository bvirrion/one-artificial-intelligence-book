import torch
from lab.nets import small_cnn


def receptive_field(layers):
    """r = 1 + sum of (k - 1) times the product of the strides before, over [(k, stride)]."""
    r, jump = 1, 1
    for k, stride in layers:
        r += (k - 1) * jump
        jump *= stride
    return r


print("by the formula:", receptive_field([(3, 1), (2, 2), (3, 1), (2, 2)]))

torch.manual_seed(0)
features = small_cnn(1, 10)[:6]  # every layer before the flatten
x = torch.randn(100, 1, 28, 28, requires_grad=True)
features(x)[:, :, 3, 3].sum().backward()
reach = x.grad.abs().sum(dim=(0, 1))
rows = reach.sum(1).nonzero().flatten().tolist()
cols = reach.sum(0).nonzero().flatten().tolist()
print(f"measured: rows {rows[0]}-{rows[-1]}, columns {cols[0]}-{cols[-1]}"
      f" -> {len(rows)} x {len(cols)} pixels")
centre = reach[rows[0] + 3:rows[-1] - 2, cols[0] + 3:cols[-1] - 2].sum() / reach.sum()
area = 16 / (len(rows) * len(cols))
print(f"share of the gradient in the central 4 x 4: {centre:.2f}, for {area:.2f} of the area")
