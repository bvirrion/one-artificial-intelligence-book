from agents import AGENTS, desk
from lab import agentkit
from lab.agentsuite import AgentTask, run_suite
from lab.tools import ToolRegistry


def shared(tasks):
    """The same tasks on one desk that every task of the run shares: nothing is reset."""
    one = agentkit.Desk(10**6)
    return [AgentTask(t.id, t.instruction, lambda sb, seed: one,
                      lambda sb, d: ToolRegistry(d.tools()),
                      lambda sb, d, tr, dt=t.meta["desk"]: agentkit.grade(dt, tr, d),
                      t.budget, meta=t.meta) for t in tasks]


oracle = AGENTS["oracle"]()
tasks = desk()
orders = {"as listed": tasks, "reads first": sorted(tasks, key=lambda t: t.id[-4:] != "read"),
          "sends first": sorted(tasks, key=lambda t: t.id[-4:] == "read")}
print(f"oracle, a fresh desk per task: {run_suite(tasks, oracle).success()}")
for name, order in orders.items():
    res = run_suite(shared(order), oracle)
    print(f"oracle, one shared desk, {name:<11}: {res.success()}")
