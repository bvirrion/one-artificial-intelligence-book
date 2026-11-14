"""Exercise 2: the paired z-test and McNemar's exact test on the same comparisons."""
from _load import S05

if __name__ == "__main__":
    run, suite, feature = S05["run"], S05["SUITE"], S05["as_model"]
    for old, new in (("v1", "v2"), ("v1", "v3"), ("v4", "v5"), ("v4", "v6")):
        diff = run(suite, feature(old)).compare(run(suite, feature(new)))
        m = diff.mcnemar
        print(f"{old} -> {new}: discordant {m.b01} up, {m.b10} down; z-test p {diff.test.p:.4f}, "
              f"McNemar p {m.p:.4f}")
