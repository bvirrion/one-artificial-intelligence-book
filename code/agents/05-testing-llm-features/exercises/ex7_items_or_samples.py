"""Exercise 7: 1,600 calls per prompt, spent on more cases or on more samples per case, at temperature 1."""
from _load import S05
from feature import case
from lab.harness import Decoding, Item, Suite

if __name__ == "__main__":
    run, suite, feature = S05["run"], S05["SUITE"], S05["as_model"]
    items = [Item(f"case-{i:04d}", note, target, {"kind": kind})
             for i, (note, target, kind) in enumerate(map(case, range(1600)))]
    big = Suite("orders-1600", items, suite.grader, decoding=Decoding(temperature=1.0))
    for n, k in ((200, 8), (800, 2), (1600, 1)):
        part = big.replace(items=items[:n])
        widths, sds = [], []
        for seed in range(5):
            diff = run(part, feature("v1"), seeds=(seed,), samples=k).compare(
                run(part, feature("v3"), seeds=(100 + seed,), samples=k))
            widths.append(diff.interval.width)
            sds.append(diff.interval.se * n ** 0.5)
        print(f"{n:4d} cases x {k} samples: mean width {sum(widths) / 5:.4f}, "
              f"sd of a case's difference {sum(sds) / 5:.3f}")
