"""Exercise 7: s08's overloaded job with a retry budget: at most 10 % of the requests seen so far, plus 10, may be
retries; past it a refused request is lost at once."""
import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path

with redirect_stdout(io.StringIO()):
    s08 = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s08_backoff.py"), run_name="ex7")


def budgeted(retries, share):
    inner, seen = s08["backoff"](retries), {"first": 0, "retries": 0}

    def wait_after(attempt, error, rng):
        if attempt == 0:
            seen["first"] += 1
        if seen["retries"] + 1 > share * seen["first"] + 10:
            return None
        wait = inner(attempt, error, rng)
        seen["retries"] += wait is not None
        return wait

    return wait_after


for share in (0.1, 0.5):
    print(f"budget {share:.0%}, 10 retries:", end=" ")
    s08["run"](budgeted(10, share))
print("no budget, 10 retries:", end=" ")
s08["run"](s08["backoff"](10))
