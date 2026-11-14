"""Exercise 3: the same comparisons as if the two runs had been on different cases."""
from _load import S05
from lab.evalstats import paired_diff, unpaired_diff

if __name__ == "__main__":
    run, suite, feature = S05["run"], S05["SUITE"], S05["as_model"]
    for old, new in (("v1", "v2"), ("v1", "v3"), ("v4", "v5"), ("v4", "v6")):
        a = list(run(suite, feature(old)).per_item().values())
        b = list(run(suite, feature(new)).per_item().values())
        p, u = paired_diff(b, a).interval, unpaired_diff(b, a).interval
        print(f"{old} -> {new}: paired {p.fmt()} width {p.width:.3f}; unpaired {u.fmt()} width {u.width:.3f}")
