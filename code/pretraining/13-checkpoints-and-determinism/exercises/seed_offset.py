"""Exercise: a resume that builds a new stream with seed + batch number, so as not to repeat the same windows."""
from _common import WEIGHTS, Counting, job, manifest, report


def reseed(old):
    return Counting(manifest, WEIGHTS, seed=1 + 1_500, buffer=1024)


def same_seed(old):
    return Counting(manifest, WEIGHTS, seed=1, buffer=1024)


report("cursor lost, same seed", job(same_seed))
report("cursor lost, seed + 1,500", job(reseed))
report("straight", job(lambda old: old))
