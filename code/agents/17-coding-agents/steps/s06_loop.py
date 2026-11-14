from lab.coder import StandIn, repair
from lab.toyrepo import BUGS, run_tests
from repos import fresh

repo, sb = fresh("dates_between_swapped")
result = repair(sb, repo, StandIn(repo, seed=0, right=0.5), attempts=10)
print("dates_between_swapped,", StandIn(repo, seed=0, right=0.5))
for a in result.attempts:
    print(f"  {a.number}. {a.patch.kind:5} {a.outcome:14} {a.patch.new.strip()[:48]:48} "
          f"{a.note or str(a.failing) + ' failing'}")

rows = []
for bug in BUGS:
    repo, sb = fresh(bug.id)
    result = repair(sb, repo, StandIn(repo, seed=0, right=0.5), attempts=10)
    hidden = run_tests(sb, repo, which="hidden").green if result.green else False
    rows.append((bug.id, result.green, hidden, len(result.attempts)))
    if result.green and not hidden:
        kept = [a.patch for a in result.attempts if a.outcome == "kept"]
        false_green = (bug.id, kept)
green = [r for r in rows if r[1]]
print(f"\n{len(BUGS)} bugs, 10 attempts each: visible tests green {len(green)}, in "
      f"{sum(r[3] for r in green) / len(green):.1f} attempts on average")
print(f"  hidden tests green too: {sum(r[2] for r in rows)}")
print("  not green:", ", ".join(r[0] for r in rows if not r[1]))
bug, kept = false_green
print(f"  green, hidden failing: {bug}, after the patches")
for patch in kept:
    print(f"    {patch.kind}: {patch.old.strip()!r} -> {patch.new.strip()!r}")
