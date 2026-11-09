"""Exercise 4: choose k on the slice you report, then on a separate slice, for several slices, and compare."""
from counting import fit, load, perplexity

train, val, alphabet = load()
v = len(alphabet)
GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
for n in (3, 5):
    fitted = fit(train, n)
    gaps = []
    for s in range(10):
        block = len(val) // 10
        report = val[s * block : (s + 1) * block]
        other = val[: s * block] + val[(s + 1) * block :]
        by_report = {k: perplexity(report, n, fitted, k, v) for k in GRID}
        k_report = min(by_report, key=by_report.get)
        by_other = {k: perplexity(other, n, fitted, k, v) for k in GRID}
        k_other = min(by_other, key=by_other.get)
        gaps.append(by_report[k_other] - by_report[k_report])
        print(f"n={n} slice {s}: k chosen on it {k_report:<6} on the rest {k_other:<6} "
              f"honest {by_report[k_other]:.4f} leaked {by_report[k_report]:.4f}")
    print(f"n={n} mean optimism {sum(gaps) / len(gaps):.4f}, largest {max(gaps):.4f}")
