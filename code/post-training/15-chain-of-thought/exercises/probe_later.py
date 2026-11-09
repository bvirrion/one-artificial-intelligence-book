"""Exercise 5: probe the direct models for each column's carry at the position that writes each answer digit,
the true leading digits fed in (teacher forcing)."""
import torch
from lab.reasoning import TOK, add_tasks, columns, trained


@torch.no_grad()
def features(model, tasks, k):
    """Features at the position that writes answer digit k+1 (k = 0 is the "="), for 5-digit answers only."""
    return model.features(torch.tensor([TOK.encode(t.prompt + t.answer[:k]) for t in tasks]))[:, -1]


def carries(tasks):
    return torch.tensor([[float(s >= 10) for *_, s in columns(t.a, t.b, 4)] for t in tasks])


def probe(x, y, xt, yt, steps=500):
    w, b = torch.zeros(x.shape[1], 4, requires_grad=True), torch.zeros(4, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(steps):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (((xt @ w + b) > 0).float() == yt).float().mean(0).tolist()


torch.manual_seed(0)
train = [t for t in add_tasks(8000, 4, seed=12) if len(t.answer) == 5][:4000]
test = [t for t in add_tasks(2000, 4, seed=11, split="test") if len(t.answer) == 5][:1000]
print(f"sums with five-digit answers: {len(train)} to fit, {len(test)} to score")
for name, updates in (("direct, 30 s", 3500), ("direct, 2 min", 14000)):
    model = trained("direct", 4, updates)
    for k, digit in enumerate(["ten-thousands", "thousands", "hundreds", "tens"]):
        acc = probe(features(model, train, k), carries(train), features(model, test, k), carries(test))
        print(f"{name}, writing the {digit:13}:", "  ".join(f"col {i + 1} {v:.2f}" for i, v in enumerate(acc)))
