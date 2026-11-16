"""Exercise 6: a smaller accident than s08's: the front end's table with only two ids swapped,
'a' and 'e', or 'm' and 'n'. Does the contract of s09 catch it, by each of its two checks?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s02_frontend import VOCAB  # noqa: E402
from s04_run import load  # noqa: E402
from s09_bug_test import contract  # noqa: E402


def swapped(a, b):
    table = list(VOCAB)
    i, j = table.index(a), table.index(b)
    table[i], table[j] = table[j], table[i]
    return tuple(table)


if __name__ == "__main__":
    model = load()[0]
    for a, b in (("a", "e"), ("m", "n")):
        same, wer = contract(model, swapped(a, b))
        alone = "caught" if wer >= 0.5 else "missed"
        print(f"'{a}' and '{b}' swapped: tables equal {same}, round-trip WER {100 * wer:.1f}%;"
              f" the round trip alone: {alone}")
