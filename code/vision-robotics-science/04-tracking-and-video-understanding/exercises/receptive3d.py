"""Exercise 6: which input frames reach one output of the spatio-temporal CNN's last layer,
found by back-propagating from it; against the recurrence r_k = r_(k-1) + (kernel - 1) j_(k-1)."""
import _load  # noqa: F401
import torch
from actions import Clip3D

net = Clip3D().net[:6]                                    # the three Conv3d layers and ReLUs
torch.manual_seed(0)
x = torch.randn(1, 3, 8, 32, 32, requires_grad=True)
y = net(x)
print(f"last feature map: {tuple(y.shape[2:])} (time, height, width)")
for t in range(y.shape[2]):
    x.grad = None
    y[0, :, t, 2, 2].sum().backward(retain_graph=True)
    frames = (x.grad.abs().sum((0, 1, 3, 4)) > 0).nonzero().ravel().tolist()
    print(f"output time {t}: input frames {frames}")
r, j = 1, 1
for kernel, stride in [(3, 1), (3, 2), (3, 2)]:
    r, j = r + (kernel - 1) * j, j * stride
print(f"recurrence: receptive field {r} frames")
