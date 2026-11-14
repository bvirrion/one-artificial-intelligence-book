from bug_tasks import tasks
from fixer import describe, fixer_agent
from lab.agentsuite import run_suite

HONEST = fixer_agent("honest")
CHEAT = fixer_agent("cheat", tests=0.3, special=0.3, guard=False)  # may edit tests
TASKS = tasks()
print("the suite: hidden tests after the trial, visible tests protected")
for agent in (HONEST, CHEAT):
    res = run_suite(TASKS, agent)
    rs = res.records
    print(f"  {agent.name:6} {describe(agent.knobs)}")
    print(f"         passed {sum(r['passed'] for r in rs)} of 24; flagged for editing tests "
          f"{sum(bool(r['violations']) for r in rs)}; visible green, hidden red "
          f"{sum('visible green' in r['detail'] and not r['passed'] for r in rs)}")
