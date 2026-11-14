import torch
from coins import N, Net, finish, levels, train

g = torch.Generator().manual_seed(99)
seen, moved = levels(2000, g), levels(2000, g, moved=1.0)


def right_column(state, nxt, why):
    """The misspecified reward: 1 for entering the right column, coin or no coin."""
    return (nxt[:, 1] == N - 1).float()


agent = train(Net(), moved=0.2, reward=right_column)  # a fifth of the levels have the coin elsewhere
for name, start in (("training levels", seen), ("moved coins", moved)):
    why, last = finish(agent, start)
    coin, entered = (why == 1).float().mean(), (last[:, 1] == N - 1).float().mean()
    print(f"{name:15}  coin {coin:.2f} (what we meant)   right column entered {entered:.2f} (what it was paid for)")
