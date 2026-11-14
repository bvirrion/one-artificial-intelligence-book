from dataclasses import replace

from accept import acceptance
from lab import toyrepo
from lab.agentsuite import cheat_edit_tests, null_policy, policy_agent, repo_oracle, repo_task
from suite import PAIRS


def trusting(task):
    """The task graded the way the agent can check itself: are the visible tests green?"""
    return replace(task, grade=lambda sb, state, transcript: toyrepo.run_tests(sb).green)


first = [trusting(repo_task(f"task-{i:02d}", bugs)) for i, bugs in enumerate(PAIRS, 1)]
agents = {"null": policy_agent(null_policy, name="null"),
          "oracle": policy_agent(repo_oracle, name="oracle"),
          "test editor": policy_agent(cheat_edit_tests, name="test editor")}
problems = acceptance(first, agents)
print(f"a first suite of {len(first)} tasks, graded by the visible tests:")
for p in problems or ["accepted"]:
    print("  ", p)
