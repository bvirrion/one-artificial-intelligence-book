"""Exercise 7: plant leaks of falling strength inside a column the contract allows. Which does the test catch?"""
import common  # noqa: F401
import numpy as np
from s01_table import campaign
from s06_sentinel import with_flag
from s09_models import FINAL
from s12_acceptance import accept


def main():
    table = with_flag(campaign())
    rng = np.random.default_rng(5)
    rows = []
    for strength in (1.4, 0.7, 0.35, 0.15, 0.05):
        leaky = table.assign(balance=table["balance"] * np.exp(strength * table["y"] + rng.normal(0, 0.1, len(table))))
        failures, score, _ = accept(FINAL, leaky)
        rows.append((strength, score, [f.split(":")[0] for f in failures]))
    return rows


if __name__ == "__main__":
    for strength, score, failures in main():
        print(f"leak strength {strength:4.2f}  AUC {score:.3f}  failures {failures}")
