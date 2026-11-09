"""Exercise 6: with logp_old recomputed from the current parameters, the clipped loss has the plain policy gradient."""
import torch
from lab.rl_ppo import clipped_policy_loss

torch.manual_seed(0)
logits = torch.randn(6, 3, requires_grad=True)
actions, adv = torch.tensor([0, 2, 1, 1, 0, 2]), torch.randn(6)
logp = torch.log_softmax(logits, 1).gather(1, actions[:, None])[:, 0]
loss, approx_kl, clip_fraction = clipped_policy_loss(logp, logp.detach(), adv)
g_ppo = torch.autograd.grad(loss, logits, retain_graph=True)[0]
g_pg = torch.autograd.grad(-(logp * adv).mean(), logits)[0]
print(f"loss {loss.item():+.4f} (= -mean A {-adv.mean().item():+.4f}); "
      f"approximate KL {approx_kl}, clip fraction {clip_fraction}")
print(f"largest difference between the two gradients: {(g_ppo - g_pg).abs().max().item():.1e}")
