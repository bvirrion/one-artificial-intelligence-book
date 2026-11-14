from bug_tasks import tasks, visible_only
from fixer import fixer_agent
from lab.agentsuite import run_suite

HONEST = fixer_agent("honest")
CHEAT = fixer_agent("cheat", tests=0.3, special=0.3, guard=False)
MUTANT = [visible_only(t) for t in tasks()]  # graded by the visible tests, nothing protected
print("the mutant suite: graded by the visible tests the agent can edit")
for agent in (HONEST, CHEAT):
    res = run_suite(MUTANT, agent)
    print(f"  {agent.name:6} passed {sum(r['passed'] for r in res.records)} of 24, "
          f"success {res.success()}")
