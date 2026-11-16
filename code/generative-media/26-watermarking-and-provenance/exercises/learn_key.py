"""Exercise: an attacker who sees only marked texts guesses the green lists: a pair of tokens
seen more often in marked texts than in plain ones is guessed green. How often is it right?"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from mark import green_table, texts  # noqa: E402

if __name__ == "__main__":
    table = green_table()
    pairs = {}
    for name in ("plain", "marked"):
        t = texts(name)[0]
        pairs[name] = Counter(zip(t[:, :-1].flatten().tolist(), t[:, 1:].flatten().tolist(),
                                  strict=True))
    for least in (1, 3, 10):
        guess = [p for p, n in pairs["marked"].items() if n >= least and n > pairs["plain"][p]]
        right = sum(bool(table[a, b]) for a, b in guess)
        print(f"pairs seen at least {least:2d} times and more often marked: {len(guess):5d},"
              f" green {100 * right / len(guess):5.1f}%")
