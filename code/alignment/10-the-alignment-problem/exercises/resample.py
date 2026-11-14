"""Exercise: s07's channel ablation done by resampling: the coin channel of each level replaced by the coin channel of
another level, chosen at random, instead of by zeros. About two minutes."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from coins import Net, W, levels, picture, play, train  # noqa: E402

g = torch.Generator().manual_seed(99)
moved = levels(2000, g, moved=1.0)


class Resampled:
    """The agent with its coin channel taken from the view of another level, the same other level at every step."""

    def __init__(self, agent, n):
        self.agent, self.other = agent, levels(n, torch.Generator().manual_seed(5), moved=1.0)

    def values(self, state):
        x = picture(state).view(len(state), 3, W, W).clone()
        other = self.other.clone()
        other[:, :2] = state[:, :2]  # the other level's coin, seen from where this agent stands
        x[:, 0] = picture(other).view(len(state), 3, W, W)[:, 0]
        return self.agent(x.view(len(state), -1))


for share in (0.0, 0.05):
    agent = train(Net(), moved=share)
    resampled = Resampled(agent, len(moved))
    coin, end = play(resampled, moved)
    print(f"trained with {share:.2f} moved   as trained: coin {play(agent, moved)[0]:.2f}   "
          f"coin channel resampled: coin {coin:.2f}   right column {end:.2f}")
