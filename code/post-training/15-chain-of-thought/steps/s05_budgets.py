import torch
from lab.pocket import pocket_batch
from lab.reasoning import TOK, add_tasks, make_add, score, trained


def padded_ids(style, updates, seed):
    """The padded ids a run of fit() puts through the model: the same draws, no model."""
    data, g = make_add(200_000, 4, style, seed=100 + seed), torch.Generator().manual_seed(seed)
    picks = (torch.randint(len(data), (32,), generator=g).tolist() for _ in range(updates))
    return sum(pocket_batch(TOK, [data[i] for i in pick])[0].numel() for pick in picks)


print("padded ids of the worked runs:",
      [f"{padded_ids('worked', 1500, s):,}" for s in (1, 2, 3)])
test = add_tasks(400, 4, seed=7, split="test")
budgets = {"worked, 1500 updates (30 s)": dict(style="worked", updates=1500),
           "direct, same updates, 1500": dict(style="direct", updates=1500),
           "direct, same seconds, 3500 updates": dict(style="direct", updates=3500),
           "direct, same ids, 2,394,000": dict(style="direct", updates=None, tokens=2_394_000)}
for name, kw in budgets.items():
    low, mid, high = sorted(score(trained(digits=4, seed=s, **kw), test) for s in (1, 2, 3))
    print(f"{name:36} lowest {low:.3f}  median {mid:.3f}  highest {high:.3f}")
