"""Machine 2 is mercurial: every time it runs the faulty instruction, bit 12 of the result flips. Every 50 steps each
rank runs the same fixed computation, and the launcher compares the fingerprints."""
from collections import Counter

from faulty import run


def odd_ones(logs):
    """For each check, the ranks whose canary differs from the majority."""
    found = {}
    for step in logs[0]["canary"]:
        seen = {rank: log["canary"][step] for rank, log in logs.items()}
        usual, _ = Counter(seen.values()).most_common(1)[0]
        found[step] = [rank for rank, h in seen.items() if h != usual]
    return found


if __name__ == "__main__":
    logs, agree = run(29798, canary_every=50, bad=(2, 1.0, 12))
    print("ranks agree on the weights:", agree)
    for step, ranks in odd_ones(logs).items():
        print(f"step {step:3d}  canaries that differ: {ranks}")
