"""Exercise 8: the softmax Jacobian diag(a) - a a^T, against autograd, and its size as one weight takes over."""
import torch

torch.manual_seed(0)
for spread in (1.0, 4.0, 16.0):
    s = (spread * torch.randn(6)).requires_grad_()
    a = torch.softmax(s, 0)
    J = torch.autograd.functional.jacobian(lambda x: torch.softmax(x, 0), s.detach())
    formula = torch.diag(a.detach()) - torch.outer(a.detach(), a.detach())
    norm = torch.linalg.matrix_norm(J, ord=2).item()
    print(f"score sd {spread:4.0f}: largest weight {a.max().item():.4f}, Jacobian gap {(J - formula).abs().max():.1e},"
          f" spectral norm {norm:.2e}")
