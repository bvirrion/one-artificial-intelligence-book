"""Weekend problem: three sources disagree. A small model of copying: independent sources, each
present with the web's coverage and right with its quality, wrong values all different, and one
source republished word for word by copy sites. Part I, majorities of equal sources; Part II,
the log-odds weights; Part III, the three rules of s05 under the model, exactly, by enumeration;
Part IV, the model against what s05 measured."""
import itertools
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from webqa import calibrate, make_web  # noqa: E402

print("Part I")
p = 0.7
binary = p**3 + 3 * p**2 * (1 - p)
distinct = p**3 + 3 * p**2 * (1 - p) + 3 * p * (1 - p) ** 2 / 3  # a three-way tie: one in three
print(f"one source {p}; three independent, two possible answers {binary:.3f}; "
      f"wrong answers all different {distinct:.3f}")
web = make_web(2)
quality, weight, group, _ = calibrate(web, [q for q in web.questions(300, seed=2)
                                            if not q.changing])
heads = sorted({g for g in group.values()})
q_of = {g: quality[g] for g in heads}
print("Part II")
for g in heads:
    print(f"  {g:18} quality {q_of[g]:.3f}  weight {math.log(q_of[g] / (1 - q_of[g])):.2f}  "
          f"sites {sum(v == g for v in group.values())}")
COVER = 0.5  # the web's coverage: each publisher writes about an entity with probability 0.5


def chance(rule):
    """P(the rule is right | some source states the fact), by enumeration."""
    right = total = 0.0
    for present in itertools.product((0, 1), repeat=len(heads)):
        if not any(present):
            continue
        p_present = math.prod(COVER if x else 1 - COVER for x in present)
        live = [g for g, x in zip(heads, present, strict=True) if x]
        for ok in itertools.product((0, 1), repeat=len(live)):
            p_ok = math.prod(q_of[g] if o else 1 - q_of[g] for g, o in zip(live, ok, strict=True))
            total += p_present * p_ok
            right += p_present * p_ok * rule(live, ok)
    return right / total


def scored(score):  # wrong values all differ; a tie is broken at random
    def rule(live, ok):
        votes = [score(g) for g in live]
        truth = sum(v for v, o in zip(votes, ok, strict=True) if o)
        wrong = [v for v, o in zip(votes, ok, strict=True) if not o]
        best = max(wrong, default=-1)
        if truth == 0 or truth < best:
            return 0
        return 1 if truth > best else 1 / (1 + wrong.count(best))
    return rule


print("Part III")
rules = {"majority, copies count": scored(lambda g: sum(v == g for v in group.values())),
         "one vote a group": scored(lambda g: 1),
         "weighted, a group": scored(lambda g: math.log(q_of[g] / (1 - q_of[g])))}
for name, rule in rules.items():
    print(f"  {name:22}: model {chance(rule):.3f}")
print("Part IV: s05 measured 0.825, 0.932 and 0.953 on the top 10")
true_tn = q_of["Town Notes"]
for shift in (-0.05, 0.05):  # the vote weighs Town Notes wrongly; its true quality is unchanged
    told = {**q_of, "Town Notes": true_tn + shift}
    rule = scored(lambda g, t=told: math.log(t[g] / (1 - t[g])))
    print(f"  Town Notes weighed as {true_tn + shift:.3f}: weighted, a group {chance(rule):.3f}")
