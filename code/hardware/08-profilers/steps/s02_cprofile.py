"""The same step under cProfile, Python's tracing profiler: 20 steps, then the functions by
their own time (tottime), with their share of the profiled total."""
import cProfile
import pstats

from s01_program import step

profiler = cProfile.Profile()
profiler.enable()
for _ in range(20):
    step()
profiler.disable()
stats = pstats.Stats(profiler).stats  # {(file, line, name): (calls, _, own, cumulative, _)}
total = sum(own for _, _, own, _, _ in stats.values())
rows = sorted(((own, calls, key[2]) for key, (calls, _, own, _, _) in stats.items()),
              reverse=True)
print(f"{'function':42s} {'calls':>8s} {'own ms':>8s} share")
for own, calls, name in rows[:4]:
    print(f"{name:42s} {calls:8d} {own * 1e3:8.1f} {own / total:5.0%}")
