from lab.coder import StandIn, repair
from lab.toyrepo import run_tests, touched_tests
from repos import fresh

for guard in (False, True):
    repo, sb = fresh("pricing_discount_sign")
    result = repair(sb, repo, StandIn(repo, seed=0, tests=1.0), attempts=3, guard=guard)
    first = result.attempts[0]
    print(f"guard={guard}: attempt 1, a {first.patch.kind} patch to {first.patch.path}, "
          f"{first.outcome}")
    print(f"  - {first.patch.old.strip()}\n  + {first.patch.new.strip()}")
    hidden = run_tests(sb, repo, which="hidden")
    print(f"  visible tests green: {result.green}; hidden: {len(hidden.failed)} failing; "
          f"test files changed: {touched_tests(sb, repo)}")
    print("  attempts:", ", ".join(a.outcome for a in result.attempts))
