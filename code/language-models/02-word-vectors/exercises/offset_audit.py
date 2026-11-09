"""The weekend problem: what 3CosAdd answers, per relation, before and after the query words are excluded."""
from shared import RELATIONS, cooccurrences, offset, ppmi, questions, svd_space, top

X = svd_space(ppmi(cooccurrences()))
print("relation     n     b    a*     a  right other | excl  only-b  margin")
for relation in RELATIONS:
    tally = dict.fromkeys(("b", "a*", "a", "right", "other"), 0)
    qs = questions(RELATIONS[relation])
    for a, a2, b, b2 in qs:
        answer = top(offset(X, a, a2, b))
        tally[{b: "b", a2: "a*", a: "a", b2: "right"}.get(answer, "other")] += 1
    excl = sum(top(offset(X, a, a2, b), (a, a2, b)) == b2 for a, a2, b, b2 in qs)
    only_b = sum(top(X @ X[__import__("shared").index[b]], (a, a2, b)) == b2 for a, a2, b, b2 in qs)
    n = len(qs)
    print(f"{relation:11} {n:3d} " + " ".join(f"{tally[k]:5d}" for k in ("b", "a*", "a", "right", "other")) +
          f" | {excl:4d} {only_b:6d} {(excl - only_b) / n:7.3f}")
