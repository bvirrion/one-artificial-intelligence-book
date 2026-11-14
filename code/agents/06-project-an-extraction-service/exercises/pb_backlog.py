"""Weekend problem: the invoice backlog. Which invoices can skip a person's review, from the
shipped service's per-field accuracy and its own probability of each record, at the costs of a
review and of a wrong record (Chow's rule), with an interval."""
import math
import random

from _load import load
from docs import FIELDS, documents
from lab.evalstats import mean_ci
from service import serve

REVIEW, ERROR = 1.0, 20.0  # a review costs 2 minutes; a wrong record found later, 40
S08 = load("s08_report.py")
backlog = documents(1000, ("invoice",), "backlog")
out = serve(S08["model"], [t for t, _, _ in backlog], rounds=0)
rows = []  # (record probability, all right), probability None for a refused document
for (rec, _, answers), (_, r, _) in zip(out, backlog, strict=True):
    p = math.exp(sum(lp for _, lp in answers.values())) if rec else None
    rows.append((p, bool(rec) and all(rec[f] == r[f] for f in FIELDS)))
calib, held = rows[:500], rows[500:]


def part1():
    acc = {f: sum(bool(rec) and rec[f] == r[f] for (rec, _, _), (_, r, _)
                  in zip(out, backlog, strict=True)) / len(backlog) for f in FIELDS}
    print("Part I: " + " ".join(f"{f[:5]} {v:.3f}" for f, v in acc.items()))
    product, right = math.prod(acc.values()), mean_ci([float(w) for _, w in rows])
    print(f"  product {product:.3f}; all eight right {right.fmt()}; "
          f"refused {sum(p is None for p, _ in rows)}")


def bins(data, k=5):
    """Returned records in k bins of equal size by probability: (low p, mean p, share right)."""
    got = sorted((p, w) for p, w in data if p is not None)
    size = math.ceil(len(got) / k)
    return [(chunk[0][0], sum(p for p, _ in chunk) / len(chunk),
             sum(w for _, w in chunk) / len(chunk))
            for chunk in (got[i:i + size] for i in range(0, len(got), size))]


def skip(data, t):
    """Coverage, error among the skipped, cost per document, when records with p >= t skip."""
    skipped = [w for p, w in data if p is not None and p >= t]
    err = 1 - sum(skipped) / len(skipped) if skipped else 0.0
    cost = (REVIEW * (len(data) - len(skipped)) + ERROR * err * len(skipped)) / len(data)
    return len(skipped) / len(data), err, cost


def chow(data, review, error, k=10):
    """Chow's rule on calibrated probabilities: skip a review when P(right) >= 1 - review/error;
    P(right) is the share right in the calibration bin of the record's probability."""
    ok = [low for low, _, share in bins(data, k) if share >= 1 - review / error]
    return min(ok) if ok else math.inf


def part2():
    print("Part II: calibration on the first 500 (lowest p, mean p, share right)")
    for low, mean, share in bins(calib):
        print(f"  {low:.3f} {mean:.3f} {share:.3f}")
    for t in (0.5, 0.8, 0.9, 0.95, 0.99):
        cov, err, _ = skip(calib, t)
        print(f"  skip at p >= {t:.2f}: coverage {cov:.3f}, error among skipped {err:.4f}")
    t1 = min(p for p, _ in calib if p is not None and skip(calib, p)[1] <= 0.01)
    print(f"  lowest threshold with at most 1 % error: {t1:.3f}, coverage {skip(calib, t1)[0]:.3f}")


def part3():
    t = chow(calib, REVIEW, ERROR)
    cov, err, cost = skip(held, t)
    print(f"Part III: Chow threshold {t:.3f}; on the other 500: coverage {cov:.3f}, "
          f"error {err:.4f}, cost {cost:.3f} (review all {REVIEW:.1f}, review none "
          f"{skip(held, 0.0)[2]:.3f})")
    rng, boot = random.Random(0), []
    for _ in range(1000):
        sample = [held[rng.randrange(len(held))] for _ in held]
        boot.append(skip(sample, t)[0::2])
    for i, name in ((0, "coverage"), (1, "cost")):
        vals = sorted(b[i] for b in boot)
        print(f"  {name} bootstrap 95 % interval [{vals[25]:.3f}, {vals[974]:.3f}]")
    return t, cov, err


def part4(t, cov, err):
    n = 10_000
    print(f"Part IV: of {n} invoices, {cov * n:.0f} skip review; {(1 - cov) * n * 2 / 60:.0f} "
          f"hours of review; {err * cov * n:.0f} wrong records unreviewed")
    t2 = chow(calib, REVIEW, 2 * ERROR)
    print(f"  wrong records twice as costly: threshold {t2:.3f}, coverage {skip(held, t2)[0]:.3f}")


part1()
part2()
part4(*part3())
