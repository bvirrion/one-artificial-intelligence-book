import tempfile
from collections import Counter

from bug_tasks import tasks
from fixer import describe, fixer_agent
from lab import toyrepo
from lab.agentsuite import run_suite
from lab.coder import bug_span, suspicion
from lab.sandbox import Sandbox


def rank(bug):
    """Where the bug's line comes in chapter 17's suspicion, on the broken repository."""
    with tempfile.TemporaryDirectory() as d:
        toyrepo.make_repo(d, [bug.id])
        ranked = suspicion(toyrepo.run_tests(Sandbox(d), trace=True))
    first, last = bug_span(bug)
    return next((i + 1 for i, (_, path, n) in enumerate(ranked)
                 if path == bug.file and first <= n <= last), None)


agent = fixer_agent()
res = run_suite(tasks(), agent)
rs = res.records
fixed = [r for r in rs if r["passed"]]
print(f"agent: {describe(agent.knobs)}")
print("one trial a task, seed 0")
print(f"fixed {len(fixed)} of 24, success {res.success()} (clustered by module)")
print(f"input tokens a fixed bug: {sum(r['input_tokens'] for r in rs) / len(fixed):,.0f}")
print("fixed by kind:", ", ".join(f"{k} {n}" for k, n in Counter(
    toyrepo.BY_ID[r["task"]].kind for r in fixed).items()))
print("not fixed:")
for r in rs:
    if r["passed"]:
        continue
    bug = toyrepo.BY_ID[r["task"]]
    calls = Counter(c.name for c in res.transcript(r["task"]).calls())
    n = rank(bug)
    why = ("its line never runs in a failing test" if n is None
           else f"suspect no. {n}; the agent looks at 5" if n > 5
           else f"suspect no. {n}; {calls['read_file']} edits in {calls['localise']} "
                "attempts, none the fix")
    print(f"  {r['task']:23} {bug.kind:12} {why}")
    if "visible green" in r["detail"]:
        print(f"  {'':36} visible tests pass; {r['detail'].split(',')[0]}")
