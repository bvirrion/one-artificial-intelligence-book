"""Exercise 5: backward chaining, MYCIN's control structure, on the same 20 rules: start from a
fix and ask only about the facts some rule needs to reach it. Counts the questions asked."""
from common import step

s = step("s05_rules.py")
RULES = s["RULES"]
CONCLUDED = {c for _, c in RULES}


def prove(goal, known, asked):
    """True if goal follows: from a fact the user confirms, or from a rule whose premises all follow."""
    if goal not in CONCLUDED:
        if goal not in asked:
            asked.append(goal)  # a fact is asked about once
        return goal in known
    return any(all(prove(p, known, asked) for p in sorted(premises))
               for premises, conclusion in RULES if conclusion == goal)


for case, goal in [("noisy chain", "fix: replace the chain"), ("flat overnight", "fix: replace the inner tube"),
                   ("noisy chain", "fix: replace the cable")]:
    asked = []
    ok = prove(goal, s["CASES"][case], asked)
    print(f"{case:15} {goal[5:]:24}: {ok!s:5} after {len(asked)} questions {asked}")
print(f"forward chaining needs every observed fact up front: the {len(s['CASES'])} cases list "
      f"{sum(len(f) for f in s['CASES'].values())} facts")
