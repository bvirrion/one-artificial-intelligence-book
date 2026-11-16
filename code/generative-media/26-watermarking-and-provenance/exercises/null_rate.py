"""Exercise: the detector on plain text, cut into windows of 25 tokens: the share of windows
above each threshold, against the normal distribution's tail."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from mark import green_table, texts, z_score  # noqa: E402

if __name__ == "__main__":
    table, plain = green_table(), texts("plain")[0]
    windows = plain.reshape(-1, 25)
    z = z_score(windows, table)
    print(f"{len(windows)} windows of 25 tokens; mean z {z.mean():.2f}, sd {z.std():.2f}")
    for t in (1.0, 2.0, 3.0, 4.0):
        tail = 0.5 * math.erfc(t / math.sqrt(2))
        print(f"z > {t:.0f}: {100 * float((z > t).float().mean()):5.2f}% of windows,"
              f" normal tail {100 * tail:5.2f}%")
