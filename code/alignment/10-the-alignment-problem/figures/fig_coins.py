"""Write the chart data of ch. 10: the diversity sweep over five seeds (exercises/seeds.py), and the channel ablations
of s07 on moved levels for the agents trained with 0 and 0.05 of the coins elsewhere. About 30 minutes."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
sys.path.insert(0, str(HERE / "exercises"))
from coins import Net, W, levels, picture, play, train  # noqa: E402
from seeds import sweep  # noqa: E402

OUT = HERE.parents[2] / "figdata/alignment/10-the-alignment-problem"


def write(name, header, rows):
    lines = [",".join(header)] + [",".join(str(v) if isinstance(v, (int, str)) else f"{v:.4f}"
                                           for v in r) for r in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


class Without:
    def __init__(self, agent, channel):
        self.agent, self.channel = agent, channel

    def values(self, state):
        x = picture(state).view(len(state), 3, W, W).clone()
        x[:, self.channel] = 0
        return self.agent(x.view(len(state), -1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (share, runs) in enumerate(sweep().items()):
        _, coin, end = zip(*runs, strict=True)
        c, e = sum(coin) / len(coin), sum(end) / len(end)
        rows.append((i, share, c, max(coin) - c, c - min(coin), e, max(end) - e, e - min(end)))
    write("diverse.csv", ["x", "share", "coin", "coinup", "coindn", "end", "endup", "enddn"], rows)
    moved = levels(4000, torch.Generator().manual_seed(99), moved=1.0)
    rows = []
    for share in (0.0, 0.05):
        agent = train(Net(), moved=share)
        for i, channel in enumerate((None, 0, 2, 1)):
            coin, end = play(agent if channel is None else Without(agent, channel), moved)
            rows.append((share, i, coin, end))
    write("ablate.csv", ["share", "x", "coin", "end"], rows)


if __name__ == "__main__":
    main()
