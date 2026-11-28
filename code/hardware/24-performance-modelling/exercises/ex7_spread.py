"""Exercise 24.7: s09's tornado with each input at 0.5x and 1.5x instead of 0.75x and 1.25x:
does the order change? A model: nothing is timed."""
import contextlib
import io

import common  # noqa: F401

with contextlib.redirect_stdout(io.StringIO()):
    import s09_sensitivity as s09

for spread in (0.25, 0.5):
    table = s09.sensitivity(s09.step, s09.base, spread=spread)
    order = sorted(table, key=lambda k: -abs(table[k][1] - table[k][0]))
    print(f"spread {spread}: " + ", ".join(f"{k} {abs(table[k][1] - table[k][0]) * 1e3:.1f}"
                                           for k in order) + " ms")
