"""Exercise 4: test a mixer. Count each domain in blocks of 4,000 windows, and compare with the weights by a
chi-square test, for the lab's stream and for the mixer of the chapter that drops a domain that runs out."""
import numpy as np
from _step import run
from lab.runcache import cache_dir
from lab.shards import ShardStream, read_manifest
from scipy.stats import chisquare

T, BLOCK = 64, 4000
manifest = read_manifest(cache_dir() / "pretraining-06" / "shards")
sizes = manifest.domains()
books = sum(n for d, n in sizes.items() if d != "code")
WEIGHTS = {d: 0.9 * n / books for d, n in sizes.items() if d != "code"} | {"code": 0.1}
expected = np.array(list(WEIGHTS.values())) * BLOCK


def test(name, draw):
    worst = []
    for _ in range(8):
        seen = [draw() for _ in range(BLOCK)]
        counts = np.array([seen.count(d) for d in WEIGHTS])
        worst.append(chisquare(counts, expected).pvalue)
    print(f"{name:>12}: p-value of each block " + " ".join(f"{p:.3g}" for p in worst)
          + ("   FAIL" if min(worst) < 0.001 else "   pass"))


lab = ShardStream(manifest, WEIGHTS, seed=0)
test("lab stream", lambda: lab.window(T)[0])
ns = run("s08_mix.py", stop='print("weights:"')
naive = ns["mixture"](WEIGHTS)
test("s08 mixer", lambda: next(naive)[0])
