from collections import Counter

from lab.sandbox import bwrap_works
from lab.toyrepo import BUGS, run_tests
from repos import fresh

repo, sb = fresh("stats_median_even")  # one planted bug; the agent is not told where
for root in ("shop", "tests"):
    print(f"{root}/:", ", ".join(p.split("/")[1].removesuffix(".py") for p in sb.files(root)))
report = run_tests(sb)
print(f"visible tests: {len(report.passed)} pass, {len(report.failed)} fail "
      f"(sandbox: {'bubblewrap' if bwrap_works() else 'rlimits only'})")
for test, message in report.failed:
    print(f"  {test}\n    {message}")
hidden = run_tests(sb, repo, which="hidden")
print(f"hidden tests: {len(hidden.passed)} pass, {len(hidden.failed)} fail")
kinds = Counter(b.kind for b in BUGS)
print(f"{len(BUGS)} bugs to plant, by kind:")
print("  " + ", ".join(f"{n} {kind}" for kind, n in kinds.items()))
