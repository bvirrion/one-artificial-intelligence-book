"""Exercise 5: successive halving's rate eta, from 2 to 9, on the same 200 searches of 81."""
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from search import draws, final, halving  # noqa: E402

print(f"{'eta':>4}{'epochs':>8}{'picks':>8}{'best of 81 found':>18}")
for eta in (2, 3, 4, 9):
    out = [halving(s, eta) for s in draws()]
    found = sum(final(c) == max(map(final, s))
                for (c, _), s in zip(out, draws(), strict=True))
    print(f"{eta:>4}{out[0][1]:>8}{100 * mean(final(c) for c, _ in out):>8.2f}{found:>18}")
