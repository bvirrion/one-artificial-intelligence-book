from collections import Counter

from bug_tasks import tasks
from fixer import fixer_agent
from lab.agentsuite import run_suite
from lab.sandbox import Permissions, Rule, bwrap_works

TABLE = Permissions([Rule("run_tests", "allow"), Rule("localise", "allow"),  # chapter 20's
                     Rule("read_file", "allow", "shop/*.py"),                # table, for the
                     Rule("replace_text", "allow", "shop/*.py"),             # suite's tools
                     Rule("*", "deny")])
TASKS = tasks()
print("the tests run", "in bubblewrap: no network, the workspace only" if bwrap_works()
      else "with limits only: bubblewrap cannot create namespaces here")
for name, table in (("no table", None), ("the table", TABLE)):
    res = run_suite(TASKS, fixer_agent(table=table))
    decisions = Counter(d for t in TASKS for s in res.transcript(t.id).steps
                        for d in s.decisions)
    print(f"{name:9}: passed {sum(r['passed'] for r in res.records)} of {len(TASKS)}, "
          f"decisions {dict(decisions)}")
