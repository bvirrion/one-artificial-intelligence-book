import random
import time
from concurrent.futures import ThreadPoolExecutor

from desk import MEDIAN, NEEDS, draw, parallel


def run(lat, workers):
    """The tools in threads, each started once the calls it needs have returned; each sleeps
    for its latency, for real. The seconds the turn's tools took on this laptop."""
    futures, start = {}, time.perf_counter()

    def call(name):
        for need in NEEDS[name]:
            futures[need].result()
        time.sleep(lat[name])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name in MEDIAN:  # every tool after those it needs
            futures[name] = pool.submit(call, name)
    return time.perf_counter() - start


rng = random.Random(3)
print("turn   one thread: sum  measured  |  five threads: critical path  measured")
for i in range(5):
    lat = draw(rng)
    crit = max(e for _, e in parallel(lat).values())
    one, five = run(lat, 1), run(lat, 5)
    print(f"{i:4} {sum(lat.values()):21.3f} {one:9.3f}  | {crit:29.3f} {five:9.3f}")
