"""Exercise 2: rule followed by turn, for each rule, median of 3 seeds."""
import statistics

from lab.conversations import RULES
from lab.sft import cached


def main() -> dict:
    out = {}
    print("median of 3 seeds          turn 1     2     3     4     5")
    for data in ("single", "ghost"):
        runs = [cached("lab.conversations:conversation_trial", data=data, seed=seed) for seed in (1, 2, 3)]
        for rule in RULES:
            out[data, rule] = [statistics.median(r["system"]["by_rule"][rule][t] for r in runs) for t in range(5)]
            print(f"{data + ', ' + rule:<26}" + "".join(f"{v:6.2f}" for v in out[data, rule]))
    return out


if __name__ == "__main__":
    main()
