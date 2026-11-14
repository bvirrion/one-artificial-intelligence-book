import textwrap

from lab.coder import bug_span, suspicion
from lab.toyrepo import BUGS, run_tests
from repos import fresh


def rank(bug, scores):
    """The lines at least as suspect as the bug's most suspect line: its rank, ties counted
    against it; None if no failing test ran the bug's lines."""
    first, last = bug_span(bug)
    mine = [s for s, f, n in scores if f == bug.file and first <= n <= last]
    return sum(s >= max(mine) for s, _, _ in scores) if mine else None


repo, sb = fresh("dates_leap_century")
report = run_tests(sb, trace=True)
print(f"{len(report.failed)} failing, {len(report.passed)} passing; the most suspect lines:")
for score, path, n in suspicion(report)[:5]:
    print(f"  {score:.3f}  {path}:{n:<3} {sb.read_text(path).splitlines()[n - 1].strip()}")
print("the bug is on line", bug_span(repo.bugs[0])[0])

ranks = {}
for bug in BUGS:
    repo, sb = fresh(bug.id)
    ranks[bug.id] = rank(bug, suspicion(run_tests(sb, trace=True)))
found = [r for r in ranks.values() if r is not None]
print(f"\n{len(BUGS)} bugs: the bug's line ranked first {sum(r == 1 for r in found)}, "
      f"in the first five {sum(r <= 5 for r in found)}, "
      f"never run by a failing test {len(BUGS) - len(found)}")
low = [f"{k} {r}" for k, r in ranks.items() if r is None or r > 5]
print(textwrap.fill("ranked below five: " + ", ".join(low), 88, subsequent_indent="  "))
