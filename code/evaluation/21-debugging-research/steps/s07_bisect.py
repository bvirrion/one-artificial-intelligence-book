from lab.configs import ddmin
from trial import run

CHANGES = {"augment": 1, "leak": 1, "smooth": 0.1, "lr": 5e-3, "fit_all": 1}  # old to new
probes = []


def too_good(names):
    """The predicate: does the old recipe with these changes score above 99.5%?"""
    score = run({n: CHANGES[n] for n in names})[0]
    probes.append(names)
    print(f"  {'+'.join(names) or '(none)':<34}{score:7.2f}")
    return score > 99.5


print("one change at a time, from the old recipe:")
alone = [n for n in CHANGES if too_good([n])]
print("one change at a time finds:", alone or "nothing")
print("delta debugging, from the full set of changes, which is too good:")
assert too_good(list(CHANGES))
before = len(probes)
found = ddmin(list(CHANGES), too_good)
print("delta debugging finds:", "+".join(found), f"in {len(probes) - before} more probes")
