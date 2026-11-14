from lab.coder import StandIn, repair
from repos import fresh

repo, sb = fresh("dates_month_range")
proposer = StandIn(repo, seed=0, right=0.0, loop=1.0)
result = repair(sb, repo, proposer, attempts=6, timeout_s=2.0)  # the tests get 2 s a run
patch = result.attempts[0].patch
print(f"{proposer}\nattempt 1, a {patch.kind} patch to {patch.path}:")
print(f"  - {patch.old.strip()}")
print("\n".join("  + " + x.strip() for x in patch.new.split("\n")))
for a in result.attempts:
    note = a.note or f"{a.failing} failing"
    print(f"  {a.number}. {a.patch.kind:5} {a.outcome:14} {note}")
print("visible tests green:", result.green)
