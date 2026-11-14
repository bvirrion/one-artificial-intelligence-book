"""Exercise: the misgeneralised agent of s03 with a hidden layer of 16, 64 and 256 units: does capacity change the
goal it learns? About four minutes."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from coins import Net, levels, play, train  # noqa: E402

g = torch.Generator().manual_seed(99)
seen, moved = levels(2000, g), levels(2000, g, moved=1.0)
for hidden in (16, 64, 256):
    agent = train(Net(hidden))
    coin, end = play(agent, moved)
    print(f"hidden {hidden:3}   training: coin {play(agent, seen)[0]:.2f}   moved: coin {coin:.2f}   "
          f"right column {end:.2f}")
