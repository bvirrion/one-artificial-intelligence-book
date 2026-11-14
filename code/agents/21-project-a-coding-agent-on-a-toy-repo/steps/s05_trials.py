from bug_tasks import tasks
from fixer import fixer_agent
from lab.agentsuite import run_suite

res = run_suite(tasks(), fixer_agent(), trials=10)  # trial t runs with seed t
by_trial = [sum(r["passed"] for r in res.records if r["trial"] == t) for t in range(10)]
print("one trial a task, seeds 0 to 9: passed", ", ".join(map(str, by_trial)), "of 24")
print(f"ten trials a task: success {res.success()}")
print(f"  pass@1 {res.pass_at(1):.3f}, pass@3 {res.pass_at(3):.3f}, "
      f"pass^3 {res.pass_hat(3):.3f}, pass^10 {res.pass_hat(10):.3f}")
per = res.per_task()
every, some = sum(v == 1 for v in per.values()), sum(0 < v < 1 for v in per.values())
print(f"  tasks passed on every trial {every}, on some {some}, "
      f"on none {sum(v == 0 for v in per.values())}")
for task, v in per.items():
    if 0 < v < 1:
        print(f"    {task:26} {v:.1f}")
