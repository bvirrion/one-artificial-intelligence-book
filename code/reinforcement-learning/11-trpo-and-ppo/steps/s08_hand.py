import torch
from lab.rl_ppo import clipped_policy_loss

# four samples: the new policy made actions 0 and 2 likelier, 1 and 3 less likely; sample 3 is padding
logp_old = torch.log(torch.tensor([0.5, 0.5, 0.2, 0.4]))
logp_new = torch.log(torch.tensor([0.65, 0.35, 0.22, 0.1]))
advantages = torch.tensor([1.0, 1.0, -2.0, 5.0])
mask = torch.tensor([1, 1, 1, 0])
loss, approx_kl, clip_fraction = clipped_policy_loss(logp_new, logp_old, advantages, mask=mask)
print(f"ratios {(logp_new - logp_old).exp().numpy().round(3)}")
print(f"loss {loss.item():.4f}  approximate KL {approx_kl:.4f}  clip fraction {clip_fraction:.4f}")
# by hand: ratio 1.3 is clipped to 1.2 (A > 0); ratio 0.7 keeps 0.7 (A > 0, the min); ratio 1.1 is inside the clip
by_hand = -(1.2 * 1.0 + 0.7 * 1.0 + 1.1 * -2.0) / 3
kl_hand = sum(r - 1 - torch.log(torch.tensor(r)).item() for r in (1.3, 0.7, 1.1)) / 3
print(f"by hand: loss {by_hand:.4f}  approximate KL {kl_hand:.4f}  clip fraction {2 / 3:.4f} (1.3 and 0.7 are outside)")
