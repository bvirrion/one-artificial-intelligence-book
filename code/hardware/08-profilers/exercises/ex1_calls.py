"""cProfile's view of the step as the helper is called 10,000, 50,000 and 200,000 times a step:
the bookkeeping's share under the profiler against its share by the stopwatch."""
import cProfile

import common  # noqa: F401
import s01_program as program
from s01_program import bookkeeping, clocked, product

profiled = cProfile.Profile()


def traced(fn):
    def run():
        profiled.enable()
        fn()
        profiled.disable()
    return run


hot = clocked(product)
for calls in (10_000, 50_000, 200_000):
    program.CALLS = calls
    plain, under = clocked(bookkeeping), clocked(traced(bookkeeping))
    print(f"{calls:7,d} calls: stopwatch share {plain / (hot + plain):5.1%}, "
          f"under cProfile {under / (hot + under):5.1%}")
