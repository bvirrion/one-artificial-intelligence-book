"""Exercise 8: the gradients of a convolution, written with unfold, against autograd."""
import torch
from torch.nn import functional as F

torch.manual_seed(0)
x = torch.randn(4, 3, 10, 10, requires_grad=True)
w = torch.randn(5, 3, 3, 3, requires_grad=True)
out = F.conv2d(x, w, padding=1)
grad_out = torch.randn_like(out)
out.backward(grad_out)

patches = F.unfold(x.detach(), 3, padding=1)  # (4, 27, 100)
g = grad_out.flatten(2)  # (4, 5, 100)
grad_w = torch.einsum("nop,nkp->ok", g, patches).reshape(w.shape)
grad_patches = torch.einsum("nop,ok->nkp", g, w.detach().flatten(1))
grad_x = F.fold(grad_patches, (10, 10), 3, padding=1)
print(f"weight gradient: largest difference {(grad_w - w.grad).abs().max():.1e}")
print(f"input gradient:  largest difference {(grad_x - x.grad).abs().max():.1e}")
flipped = F.conv_transpose2d(grad_out, w.detach(), padding=1)
print(f"input gradient as a transposed convolution: {(flipped - x.grad).abs().max():.1e}")
