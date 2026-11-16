"""Two-tower retrieval on the generated shop's catalogue (chapter 15)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lab.recsim import CATEGORIES, make_recsim

torch.manual_seed(0)
world = make_recsim(seed=0)  # generated: 5,000 users, 2,000 items, 120 days
log = world.log()
N, PAD, H = world.n_items, world.n_items, 20  # items, the padding id, history length


def leave_last_out(log):
    """Chapter 14's split: each user's last view, if of an item new to them, is the test."""
    last = log.groupby("user").tail(1)
    train = log.drop(last.index)
    seen, trained = set(zip(train.user, train.item, strict=True)), set(train.user)
    keep = [(u, i) not in seen and u in trained for u, i in zip(last.user, last.item, strict=True)]
    return train, last[keep]


def padded(items):
    """The last H items, the most recent first, padded with PAD to length H."""
    h = items[-H:][::-1]
    return np.pad(h, (0, H - len(h)), constant_values=PAD)


def examples(train):
    """One example per training view of an item new to the user: the views before it, and it."""
    hist, target = [], []
    for items in train.groupby("user").item.apply(np.array):
        for t in range(1, len(items)):
            if items[t] not in items[:t]:
                hist.append(padded(items[:t]))
                target.append(items[t])
    return torch.tensor(np.stack(hist)), torch.tensor(target)


train, test = leave_last_out(log)
history = train.groupby("user").item.apply(np.array)  # each user's training views, in time order
users, held = test.user.to_numpy(), test.item.to_numpy()
test_hist = torch.tensor(np.stack([padded(history[u]) for u in users]))
X, Y = examples(train)
count = np.bincount(Y.numpy(), minlength=N)  # each item's training positives

meta = world.items()  # what the shop knows of an item: category, price, launch day
C = len(CATEGORIES)
category = torch.tensor(np.append(meta.category.cat.codes, 0))  # PAD gets 0, always masked
lp = np.log(meta.price.to_numpy())
numeric = torch.tensor(np.c_[(lp - lp.mean()) / lp.std(), meta.launch_day / world.days],
                       dtype=torch.float32)


class Towers(nn.Module):
    """A user tower over the user's last H views and an item tower over its id and features."""

    def __init__(self, d=32, h=64):
        super().__init__()
        self.history = nn.Embedding(N + 1, d, padding_idx=PAD)
        self.user = nn.Sequential(nn.Linear(d + C, h), nn.ReLU(), nn.Linear(h, d))
        self.ids = nn.Embedding(N, d)
        self.category = nn.Embedding(C, 8)
        self.item = nn.Sequential(nn.Linear(d + 8 + 2, h), nn.ReLU(), nn.Linear(h, d))

    def users(self, hist):
        mask = (hist != PAD).float()[..., None]
        n = mask.sum(1).clamp(min=1)
        mean = (self.history(hist) * mask).sum(1) / n  # the mean of the viewed items' vectors
        share = (F.one_hot(category[hist], C) * mask).sum(1) / n  # the categories viewed
        return F.normalize(self.user(torch.cat([mean, share], 1)), dim=1)

    def items(self, i):
        x = torch.cat([self.ids(i), self.category(category[i]), numeric[i]], 1)
        return F.normalize(self.item(x), dim=1)


model = Towers()
size = {"user": 0, "item": 0}
for name, p in model.named_parameters():
    size["user" if name.startswith(("history", "user")) else "item"] += p.numel()
print(f"{len(Y):,} training examples, {len(users):,} test users")
print(f"user tower {size['user']:,} parameters, item tower {size['item']:,}")
with torch.no_grad():
    u, v = model.users(test_hist[:2]), model.items(torch.arange(N))
print("user vectors", tuple(u.shape), "item vectors", tuple(v.shape))
print("untrained scores of the first user, three items:", (u[0] @ v[:3].T).numpy().round(3))
