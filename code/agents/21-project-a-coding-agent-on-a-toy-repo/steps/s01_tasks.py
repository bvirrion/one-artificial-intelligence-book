from bug_tasks import kinds, tasks
from lab.agentsuite import check_suite

TASKS = tasks()
t = TASKS[0]
print(f"{len(TASKS)} tasks, one planted bug each, in "
      f"{len({x.meta['cluster'] for x in TASKS})} modules; each repository is written by")
print("lab.toyrepo in a fresh sandbox for every trial, nothing downloaded")
print("kinds of bug:\n  " + ", ".join(f"{k} {n}" for k, n in kinds(TASKS).items()))
print(f"task {t.id}:\n  {t.instruction!r}")
print(f"  tools: {', '.join(t.meta['tools'])}")
print(f"  budget {t.budget.steps} steps; visible tests protected: {t.meta['protected']}")
problems = check_suite(TASKS)
print("check_suite (null agent, oracle twice, test editor):", "; ".join(problems) or "sound")
