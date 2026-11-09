"""Share of steps in front of the TV (the four cells x < 0.2, y > 0.8) and goals in the last 10 batches, for each bonus
and seed, with the TV on and off, from the cached runs of s06 to s08, each loaded from its own step so that the cache
keys match."""
import numpy as np
from common import load, write_rows

STEPS = {False: {"count": load("s06_hash"), "rnd": load("s07_rnd")}, True: load("s08_tv")}
STEPS[False]["curiosity"] = STEPS[False]["rnd"]
rows = []
for k, method in enumerate(("count", "rnd", "curiosity")):
    for tv in (False, True):
        for seed in range(3):
            run = (STEPS[True] if tv else STEPS[False][method])["trained"](seed, method, tv)
            visits = np.array(run["visits"])
            rows.append([k + 0.12 * (seed - 1) + (0.3 if tv else -0.3), method, int(tv), seed,
                         visits[:2, 9:].sum() / visits.sum(), sum(run["goals"][-10:])])
write_rows("tv.csv", ["x", "method", "tv", "seed", "share", "goals"], rows)
for r in rows:
    print(f"{r[1]:9s} tv {r[2]} seed {r[3]}: share {r[4]:.1%}, goals {r[5]}")
