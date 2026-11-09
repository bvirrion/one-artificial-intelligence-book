import torch

# Four replies to 3+4=?, a reference policy over them, and a reward for each.
REPLIES = ["7", "Sure! 7", "8", "Sure! 8"]
ref = torch.tensor([0.40, 0.20, 0.30, 0.10])
reward = torch.tensor([1.0, 1.5, 0.0, 0.5])
beta = 0.5


def objective(pi):
    """The KL-penalised objective: expected reward minus beta times KL(pi || ref)."""
    return (pi * reward).sum() - beta * (pi * (pi / ref).log()).sum()


# Brute force: gradient ascent on the logits of pi, from the reference.
logits = ref.log().clone().requires_grad_(True)
opt = torch.optim.Adam([logits], lr=0.05)
for _ in range(3000):
    loss = -objective(logits.softmax(0))
    opt.zero_grad()
    loss.backward()
    opt.step()
searched = logits.softmax(0).detach()

closed = ref * (reward / beta).exp()
closed = closed / closed.sum()
print("reply      reference  reward  searched  closed form")
for i, r in enumerate(REPLIES):
    print(f"{r:<9}  {ref[i]:9.3f}  {reward[i]:6.2f}  {searched[i]:8.4f}  {closed[i]:11.4f}")
print(f"objective: searched {objective(searched):.6f}, closed form {objective(closed):.6f}")
print(f"largest gap between the two policies: {(searched - closed).abs().max():.2e}")

# Invert: from the optimal policy and the reference alone, beta times the log-ratio gives the
# reward up to one constant.
implied = beta * (closed / ref).log()
print("reply      reward  beta*log(pi*/ref)  difference")
for i, r in enumerate(REPLIES):
    print(f"{r:<9}  {reward[i]:6.2f}  {implied[i]:17.4f}  {reward[i] - implied[i]:10.4f}")
print(f"beta * log Z = {beta * (ref * (reward / beta).exp()).sum().log():.4f}")
print(f"reward gap Sure! 7 - 7: true {reward[1] - reward[0]:.4f}, from the log-ratios "
      f"{implied[1] - implied[0]:.4f}")
