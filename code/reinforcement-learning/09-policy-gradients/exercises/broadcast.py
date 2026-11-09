"""Exercise 3: what the column of returns does to the loss."""
import torch

logp = torch.log(torch.tensor([0.5, 0.25, 0.8]))
g = torch.tensor([3.0, 2.0, 1.0])
right = -(logp * g).sum()
wrong = -(logp * g[:, None]).sum()
print(f"shape {tuple((logp * g[:, None]).shape)}; right {right:.4f}; wrong {wrong:.4f};"
      f" sum(logp) * sum(g) {-(logp.sum() * g.sum()):.4f}")
grad_wrong = torch.autograd.functional.jacobian(lambda lp: -(lp * g[:, None]).sum(), logp)
print("gradient with respect to each log-probability, wrong:", grad_wrong.numpy().round(4).tolist(),
      " right:", (-g).numpy().tolist())
