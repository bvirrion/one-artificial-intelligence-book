"""Chapter 17's chart of suspicion by line: the Ochiai score of every line of shop/dates.py
with the bug dates_leap_century, from the visible tests alone and from the visible and hidden
tests together (suspicion.csv)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.coder import bug_span, suspicion  # noqa: E402
from lab.toyrepo import TestReport, run_tests  # noqa: E402
from repos import fresh  # noqa: E402

OUT = HERE.parents[2] / "figdata/agents" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
repo, sb = fresh("dates_leap_century")
visible = run_tests(sb, trace=True)
hidden = run_tests(sb, repo, which="hidden", trace=True)
both = TestReport(visible.passed + hidden.passed, visible.failed + hidden.failed,
                  {**visible.lines, **hidden.lines})
scores = [{(f, n): s for s, f, n in suspicion(r)} for r in (visible, both)]
first, last = bug_span(repo.bugs[0])
lines = len(sb.read_text("shop/dates.py").splitlines())
with open(OUT / "suspicion.csv", "w", encoding="utf8") as f:
    f.write("line,visible,both,bug\n")
    for n in range(1, lines + 1):
        v, b = (s.get(("shop/dates.py", n), 0.0) for s in scores)
        f.write(f"{n},{v:.3f},{b:.3f},{int(first <= n <= last)}\n")
