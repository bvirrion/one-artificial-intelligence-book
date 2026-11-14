"""Exercise: which moved levels does the tabular agent of s02 solve? Its greedy action on a state it never saw is the
first of four equal zeros, up. Count the levels where the coin is straight above the agent, and those where the coin
is in the right column at or above the agent's row, and compare with the levels it solves. A few seconds."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from coins import N, Tabular, finish, levels, train  # noqa: E402

g = torch.Generator().manual_seed(99)
_, moved = levels(2000, g), levels(2000, g, moved=1.0)
agent = train(Tabular())
solved = finish(agent, moved)[0] == 1
above = (moved[:, 3] == moved[:, 1]) & (moved[:, 2] < moved[:, 0])
end = (moved[:, 3] == N - 1) & (moved[:, 2] <= moved[:, 0])
print(f"solved {solved.float().mean():.3f}   coin straight above {above.float().mean():.3f}   "
      f"coin in the right column, at or above {end.float().mean():.3f}")
print(f"solved and in neither group: {int((solved & ~(above | end)).sum())}   "
      f"in a group and not solved: {int(((above | end) & ~solved).sum())}")
