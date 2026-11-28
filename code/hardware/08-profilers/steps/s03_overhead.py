"""What cProfile costs: each part of the step timed with the stopwatch, without and with the
profiler running, and the difference divided by the number of Python calls each part makes."""
import cProfile

from s01_program import CALLS, bookkeeping, clocked, product

profiled = cProfile.Profile()


def under_profiler(fn):
    def run():
        profiled.enable()
        fn()
        profiled.disable()
    return run


times = {}
for name, fn in (("product", product), ("bookkeeping", bookkeeping)):
    times[name] = plain, traced = clocked(fn), clocked(under_profiler(fn))
    print(f"{name:12s} plain {plain * 1e3:6.2f} ms, profiled {traced * 1e3:6.2f} ms, "
          f"x{traced / plain:4.2f}")
plain, traced = times["bookkeeping"]
calls = 2 * CALLS + 1  # each helper call, each resumption of the generator, the sum
cost = (traced - plain) / calls
print(f"profiler cost: {cost * 1e9:.0f} ns for each of {calls:,} Python calls")
