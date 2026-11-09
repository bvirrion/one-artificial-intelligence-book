"""Exercise 4: what one enormous gradient value does to one weight under AdamW and under plain SGD. The weight's
gradient is 1e-3 at every step, except at step 300, where an exponent flip makes it 1.8e35."""
import torch


def updates(make):
    w = torch.zeros(1, requires_grad=True)
    opt, sizes = make([w]), []
    for step in range(2000):
        w.grad = torch.tensor([1.8e35 if step == 300 else 1e-3])
        before = w.item()
        opt.step()
        sizes.append(abs(w.item() - before))
    return sizes, opt.state[w]


adam, state = updates(lambda p: torch.optim.AdamW(p, lr=3e-3, weight_decay=0.0))
sgd, _ = updates(lambda p: torch.optim.SGD(p, lr=3e-3))
print(f"AdamW: step 299 moves {adam[299]:.2e}, step 300 {adam[300]:.2e}, step 301 {adam[301]:.2e}, "
      f"step 1999 {adam[1999]:.2e}; steps after 300 that move it: {sum(s > 0 for s in adam[300:])}")
print(f"AdamW's second moment at the end: {state['exp_avg_sq'].item()}; 1.8e35 squared in float32: "
      f"{(torch.tensor(1.8e35) ** 2).item()}")
print(f"SGD:   step 299 moves {sgd[299]:.2e}, step 300 {sgd[300]:.2e}, step 301 {sgd[301]:.2e}")
