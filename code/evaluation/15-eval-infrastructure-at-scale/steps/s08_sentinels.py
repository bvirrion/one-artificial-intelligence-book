from graders import checks_suite, sentinels
from matrix import suites

cells = suites() + [checks_suite()]
bad = []
for suite in cells:
    low, high = sentinels(suite)
    if low != 0.0 or high != 1.0:
        bad.append((suite.name, low, high))
print(f"{len(cells)} suites checked with a null and an oracle model; {len(bad)} failed")
for name, low, high in bad:
    print(f"  {name}: null {low:.2f} (should be 0), oracle {high:.2f} (should be 1)")
