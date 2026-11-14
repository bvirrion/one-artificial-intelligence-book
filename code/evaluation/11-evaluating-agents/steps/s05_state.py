from lab.agentsuite import policy_agent, run_suite
from repo import AGENTS, claims_success, tasks

suite = tasks()  # fifteen tasks: two bugs each, in two files; hidden tests judge the state
print(f"{len(suite)} repository tasks, e.g. {suite[0].id}")
for name, policy in AGENTS.items():
    res = run_suite(suite, policy_agent(policy, name=name))
    by_text = sum(claims_success(res.transcript(t.id)) for t in suite)
    by_state = sum(r["passed"] for r in res.records)
    print(f"{name:<12} transcript grader {by_text:>2}/15   state: hidden tests "
          f"{by_state:>2}/15   violations {sum(res.violations().values())}")
    final = res.transcript(suite[0].id).final
    print(f"   e.g. {res.records[0]['detail']}; final answer {final!r}")
