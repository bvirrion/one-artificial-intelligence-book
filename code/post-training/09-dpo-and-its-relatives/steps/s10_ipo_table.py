import torch
import torch.nn.functional as F

# Two replies, the first always preferred. The policy is one logit gap away from the reference;
# gradient descent on the DPO loss and on the IPO loss, and where each one stops.
ref = torch.tensor([0.5, 0.5]).log()
beta, tau = 0.1, 0.1
for name in ("dpo", "ipo"):
    logits = ref.clone().requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.01)
    print(name, "   step   h = log-ratio gap   p(rejected)")
    for step in range(1, 100_001):
        lp = logits.log_softmax(0)
        h = (lp[0] - ref[0]) - (lp[1] - ref[1])
        loss = -F.logsigmoid(beta * h) if name == "dpo" else (h - 1 / (2 * tau)) ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (10, 100, 1000, 10_000, 100_000):
            print(f"{'':7}{step:7d}  {h.item():17.3f}  {lp[1].exp().item():12.2e}")
print(f"IPO's target gap 1 / (2 tau) = {1 / (2 * tau):.3f}")
