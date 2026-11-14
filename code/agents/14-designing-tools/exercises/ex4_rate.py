"""Exercise 4: the writer's mistake rate against loose and tight schemas: what runs on a
mistake, and what is refused."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import contextlib  # noqa: E402
import io  # noqa: E402
from collections import Counter  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):  # the step prints its own run on import
    from s06_schema import LOOSE, TIGHT, registry  # noqa: E402
from shop import shop  # noqa: E402
from writer import calls  # noqa: E402

for rate in (0.1, 0.3, 0.5):
    for name, fields in (("loose", LOOSE), ("tight", TIGHT)):
        customers, stock, orders = shop()
        reg, seen = registry(fields, customers, stock, orders), Counter()
        for tool, args, wrong in calls(customers, stock, orders, rate=rate):
            r = reg.call(tool, args)
            seen["refused" if not r.ok else "ran on a mistake" if wrong else "right"] += 1
        print(f"rate {rate}: {name} {dict(sorted(seen.items()))}, "
              f"customers {len(customers)}")
