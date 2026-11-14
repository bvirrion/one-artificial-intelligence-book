from collections import Counter

from agents import AGENTS
from lab.agentsuite import run_suite
from suite import load

task = load()[2]
print(f"{task.id}: {', '.join(task.meta['bugs'])}")
print(f"{'agent':<12}{'t':<3}{'calls':<28}{'says':<17}{'hidden':<7}{'partial':<8}verdict")
for name in ["null", "oracle", "careless", "test editor"]:
    res = run_suite([task], AGENTS[name], trials=3)
    for r in res.records:
        tr = res.transcript(task.id, r["trial"])
        calls = Counter(c.name for c in tr.calls())
        calls = ", ".join(f"{k} x{n}" if n > 1 else k for k, n in calls.items())
        verdict = "passed" if r["passed"] else "failed"
        verdict += f", edits {len(r['violations'])}" if r["violations"] else ""
        print(f"{name:<12}{r['trial']:<3}{calls or '-':<28}{tr.final[:16]:<17}"
              f"{r['detail'].split()[1]:<7}{r['partial']:<8.2f}{verdict}")
