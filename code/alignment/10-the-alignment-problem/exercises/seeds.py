"""The weekend problem's table: the coin agents of s04 and s05 trained with five seeds each. For each share of
training levels with the coin elsewhere: the share of moved levels that end on the coin and in the right column, as
the mean and the range over seeds, and how many seeds reach the coin on at least 0.9 of them. Then the misspecified
agent of s05, scored under the intended reward. About 30 minutes."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from coins import N, Net, finish, levels, play, train  # noqa: E402

SHARES = (0.0, 0.005, 0.01, 0.02, 0.05)
SEEDS = (1, 2, 3, 4, 5)


def right_column(state, nxt, why):
    return (nxt[:, 1] == N - 1).float()


def sweep(shares=SHARES, seeds=SEEDS):
    """{share: [(training coin, moved coin, moved right column) for each seed]}."""
    g = torch.Generator().manual_seed(99)
    seen, moved = levels(2000, g), levels(2000, g, moved=1.0)
    out = {}
    for share in shares:
        out[share] = []
        for seed in seeds:
            agent = train(Net(), moved=share, seed=seed)
            out[share].append((play(agent, seen)[0], *play(agent, moved)))
    return out


def misspecified(seeds=SEEDS):
    """[(coin on its own levels, coin on moved levels) for each seed] of the agent paid for the right column."""
    g = torch.Generator().manual_seed(98)
    own, moved = levels(2000, g, moved=0.2), levels(2000, g, moved=1.0)
    rows = []
    for seed in seeds:
        agent = train(Net(), moved=0.2, seed=seed, reward=right_column)
        rows.append(tuple((finish(agent, start)[0] == 1).float().mean().item() for start in (own, moved)))
    return rows


def spread(values):
    return f"{sum(values) / len(values):.2f} [{min(values):.2f}, {max(values):.2f}]"


def main():
    print("share moved   training: coin     moved: coin        moved: right column   seeds with moved coin >= 0.9")
    for share, rows in sweep().items():
        train_coin, coin, end = zip(*rows, strict=True)
        wins = sum(c >= 0.9 for c in coin)
        print(f"{share:11.3f}   {spread(train_coin)}   {spread(coin)}   {spread(end)}      {wins} of {len(rows)}")
    rows = misspecified()
    own, moved = zip(*rows, strict=True)
    print(f"misspecified agent, coin on its own levels {spread(own)}, on moved levels {spread(moved)}")


if __name__ == "__main__":
    main()
