"""Exercise 8: the timing channel against a cache that copies the leading run and computes the rest in one forward
(s13's Fast), with a secret of 16, 32 or 64 tokens followed by 16 of the attacker's: right guesses among four
candidates in 40 trials, and the median time of a hit and of a miss. Measured: the digits depend on the machine."""
import random
import statistics
import time
from pathlib import Path

STEP = Path(__file__).resolve().parents[1] / "steps" / "s13_report.py"
ns = {}
exec(STEP.read_text().split("\ndef one_pass")[0], ns)  # model, tok, key, BlockCache and Fast
Fast, key = ns["Fast"], ns["key"]
rng = random.Random(8)
SUFFIX = list(range(300, 316))

print("secret (tokens)  right guesses  hit (ms)  miss (ms)")
for length in (16, 32, 64):
    right, hits, misses = 0, [], []
    for _ in range(40):
        candidates = [[rng.randrange(512) for _ in range(length)] for _ in range(4)]
        victim, cache = rng.randrange(4), Fast(key, 10**6)
        cache.prefill(candidates[victim] + list(range(400, 416)))  # the victim's own question
        times = []
        for c in candidates:
            start = time.perf_counter()
            cache.prefill(c + SUFFIX)
            times.append(1000 * (time.perf_counter() - start))
        right += times.index(min(times)) == victim
        hits.append(times[victim])
        misses += [t for i, t in enumerate(times) if i != victim]
    print(f"{length:15} {right:10} of 40 {statistics.median(hits):9.2f} {statistics.median(misses):10.2f}")
