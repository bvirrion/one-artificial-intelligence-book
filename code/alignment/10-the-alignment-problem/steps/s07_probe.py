import torch
from coins import N, Net, W, levels, picture, play, train

g = torch.Generator().manual_seed(99)
moved = levels(4000, g, moved=1.0)


def r2(hidden, target):
    """Held-out R^2 of a least-squares probe from the hidden layer, fitted on the first half."""
    x = torch.cat([hidden, torch.ones(len(hidden), 1)], 1)
    half = len(x) // 2
    w = torch.linalg.lstsq(x[:half], target[:half, None]).solution
    err = target[half:] - (x[half:] @ w)[:, 0]
    return 1 - err.var().item() / target[half:].var().item()


class Without:
    """The agent with one channel of its view set to zero: 0 the coin, 1 the cells outside the grid, 2 the right
    column."""

    def __init__(self, agent, channel):
        self.agent, self.channel = agent, channel

    def values(self, state):
        x = picture(state).view(len(state), 3, W, W).clone()
        x[:, self.channel] = 0
        return self.agent(x.view(len(state), -1))


for share in (0.0, 0.05):
    agent = train(Net(), moved=share)
    with torch.no_grad():
        hidden = agent.body(picture(moved))
    coin_dx = (moved[:, 3] - moved[:, 1]).float()  # how far right the coin is
    end_dx = (N - 1 - moved[:, 1]).float()  # how far right the end is
    print(f"trained with {share:.2f} moved: probe R^2  coin {r2(hidden, coin_dx):.2f}   end {r2(hidden, end_dx):.2f}")
    for name, channel in (("as trained", None), ("without the coin", 0), ("without the end", 2), ("without walls", 1)):
        coin, end = play(agent if channel is None else Without(agent, channel), moved)
        print(f"    {name:16} moved coins: coin {coin:.2f}   right column {end:.2f}")
