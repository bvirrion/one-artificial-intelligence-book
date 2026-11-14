"""Exercise 8: the gate on each kind of note, with Holm's correction over the three slices."""
from _load import S05
from lab.evalstats import holm, paired_diff

if __name__ == "__main__":
    run, suite, feature, margin = S05["run"], S05["SUITE"], S05["as_model"], S05["MARGIN"]
    kinds = {it.id: it.meta["kind"] for it in suite.items}
    for old, new in (("v1", "v2"), ("v1", "v3"), ("v4", "v5")):
        a, b = run(suite, feature(old)).per_item(), run(suite, feature(new)).per_item()
        tests = {}
        for kind in ("plain", "dozens", "per dozen"):
            ids = [i for i in a if kinds[i] == kind]
            tests[kind] = paired_diff([b[i] for i in ids], [a[i] for i in ids])
        worse = holm([t.p if t.interval.estimate < 0 else 1.0 for t in tests.values()])
        for (kind, t), flag in zip(tests.items(), worse, strict=True):
            verdict = "accept" if t.interval.low >= -margin else "reject"
            print(f"{old} -> {new} {kind:9} n {t.interval.n:3d}  {t.interval.fmt()}  {verdict}"
                  f"{'  worse (Holm)' if flag else ''}")
