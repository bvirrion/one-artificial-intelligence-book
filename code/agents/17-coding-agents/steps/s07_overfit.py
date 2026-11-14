from lab.coder import StandIn, repair
from lab.toyrepo import BUGS, run_tests
from repos import fresh

repo, sb = fresh("stats_median_even")
proposer = StandIn(repo, seed=0, special=1.0)
result = repair(sb, repo, proposer, attempts=10)
patch = result.attempts[0].patch
print(f"{proposer}\nattempt 1: a {patch.kind} patch to {patch.path}, "
      f"{result.attempts[0].outcome}")
print("\n".join("  + " + x for x in patch.new.splitlines()[1:]))
hidden = run_tests(sb, repo, which="hidden")
print(f"visible tests green: {result.green}; hidden: {len(hidden.failed)} failing")
for test, message in hidden.failed:
    print(f"  {test.rsplit('.', 1)[1]}: {message}")

for special in (0.1, 0.3):
    visible = both = 0
    for bug in BUGS:
        for seed in range(3):
            repo, sb = fresh(bug.id)
            result = repair(sb, repo, StandIn(repo, seed=seed, special=special), attempts=10)
            visible += result.green
            both += result.green and run_tests(sb, repo, which="hidden").green
    print(f"special={special}: 72 runs, visible green {visible}, hidden green too {both}, "
          f"false greens {visible - both}")
