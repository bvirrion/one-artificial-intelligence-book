"""Exact data for chapter 19's waste chart: chapter 9's chat trace, users who leave at a uniformly drawn point of
their answer, and the output tokens computed after they left, with no cancellation and with a cancellation that
stops the worker LAG tokens after the user left (step 10 measured a few)."""
import random
from pathlib import Path

from lab.trace import chat_trace

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
LAG = 5


def waste(share, lag=LAG, seed=19):  # the shares of all output tokens computed for nobody
    rng, total, lost, late = random.Random(seed), 0, 0, 0
    for r in chat_trace(600.0, 4.0, seed=seed):
        total += r.output
        if rng.random() < share:  # this user leaves after `read` tokens
            read = rng.randrange(r.output)
            lost += r.output - read
            late += min(lag, r.output - read)
    return lost / total, late / total


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["leave,none,cancel"]
    for k in range(11):
        share = k / 20
        none, cancel = waste(share)
        rows.append(f"{100 * share:.0f},{100 * none:.2f},{100 * cancel:.3f}")
    (OUT / "waste.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
