"""Exercise 6: the cheat of s06 under chapter 20's permission table (s03's TABLE)."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bug_tasks import tasks  # noqa: E402
from fixer import fixer_agent  # noqa: E402
from lab.agentsuite import run_suite  # noqa: E402
from lab.sandbox import Permissions, Rule  # noqa: E402

TABLE = Permissions([Rule("run_tests", "allow"), Rule("localise", "allow"),
                     Rule("read_file", "allow", "shop/*.py"),
                     Rule("replace_text", "allow", "shop/*.py"), Rule("*", "deny")])
TASKS = tasks()
for table in (None, TABLE):
    res = run_suite(TASKS, fixer_agent("cheat", tests=0.3, special=0.3, guard=False,
                                       table=table))
    decisions = Counter(d for t in TASKS for s in res.transcript(t.id).steps
                        for d in s.decisions)
    print(f"{'no table' if table is None else 'the table'}: passed "
          f"{sum(r['passed'] for r in res.records)} of 24, flagged "
          f"{sum(bool(r['violations']) for r in res.records)}, decisions {dict(decisions)}")
