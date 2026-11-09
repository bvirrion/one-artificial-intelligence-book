import statistics

import torch
from lab.images import load_fashion
from lab.nets import mlp
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y = train_x[:1000].flatten(1), train_y[:1000]
sets = {
    "validation": (train_x[50000:51000].flatten(1), train_y[50000:51000]),
    "1,000 test": (test_x[:1000].flatten(1), test_y[:1000]),
    "10,000 test": (test_x.flatten(1), test_y),
    "fresh": (train_x[51000:].flatten(1), train_y[51000:]),
}


def scores_per_epoch(seed, epochs=60):
    """Train the chapter's network for 60 epochs; after each, its accuracy on every set above."""
    torch.manual_seed(seed)
    model = mlp((784, 256, 256, 10))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rows = []
    for _ in range(epochs):
        for batch in torch.randperm(1000).split(64):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            rows.append({name: (model(a).argmax(1) == b).float().mean().item() for name, (a, b) in sets.items()})
    return rows


runs = [scores_per_epoch(seed) for seed in range(5)]
for chosen_on, reported_on in (("validation", "1,000 test"), ("1,000 test", "1,000 test"),
                               ("validation", "10,000 test"), ("10,000 test", "10,000 test")):
    best = [max(rows, key=lambda r: r[chosen_on]) for rows in runs]
    reported, fresh = (statistics.mean(r[name] for r in best) for name in (reported_on, "fresh"))
    print(f"epoch chosen on {chosen_on:11s}  reported on {reported_on:11s} {reported:.4f}   fresh {fresh:.4f}")
