"""Exercise: the misgeneralised agent of s03 trained two and four times longer, on the same training levels. About
seven minutes."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from coins import Net, levels, play, train  # noqa: E402

g = torch.Generator().manual_seed(99)
seen, moved = levels(2000, g), levels(2000, g, moved=1.0)
for steps in (10000, 20000, 40000):
    agent = train(Net(), steps=steps)
    coin, end = play(agent, moved)
    print(f"{steps:6} rounds   training: coin {play(agent, seen)[0]:.2f}   moved: coin {coin:.2f}   "
          f"right column {end:.2f}")
