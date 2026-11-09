"""Exercise 6: how few clues does greedy removal reach?"""
import common  # noqa: F401
from s10_sudoku import Plain, Smallest, depth_first, make_puzzle


def runs(seeds=10):
    rows = []
    for seed in range(seeds):
        clues, _ = make_puzzle(seed, 17)
        rows.append((seed, len(clues), depth_first(Smallest(clues))[1], depth_first(Plain(clues), limit=300_000)))
    return rows


if __name__ == "__main__":
    print("seed, clues left, smallest-domain tries, plain (solved or None, tries up to a limit)")
    for seed, count, tries, (solved, plain) in runs():
        print(seed, count, tries, "solved" if solved else "over the limit", plain)
