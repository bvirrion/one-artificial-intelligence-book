"""Exercise 7: where the choice reverses, in simulation: B - A goodput against the load a
worker, for two and sixteen workers, with the bounded variant beside them."""
from common import step
from lab.servesim import fleet

F = step("s11_sim_scale")
Q = F["D"]["Q"]
for n in (2, 16):
    for per in (2.0, 4.0, 8.0, 12.0, 16.0):
        trace = F["D"]["T"]["make"](per * n, F["SECONDS"])
        g = {k: Q["goodput"](fleet(trace, F["Design"](k), F["GPU"], n, F["SLOTS"],
                                   cache_blocks=F["CACHE"]), F["SECONDS"])
             for k in ("A", "B", "B, bounded")}
        print(f"{n:2} workers, {len(trace) / F['SECONDS'] / n:4.1f} requests/s a worker: "
              f"A {g['A']:6.1f}, B - A {g['B'] - g['A']:+6.1f}, "
              f"bounded - A {g['B, bounded'] - g['A']:+6.1f}")
