"""Exercise 6: the same questions the other way round: plural to singular, symbol to element."""
from shared import RELATIONS, cooccurrences, offset, ppmi, questions, svd_space, top

X = svd_space(ppmi(cooccurrences()))
for relation in ("plural", "past tense", "symbol"):
    qs = [(a2, a, b2, b) for a, a2, b, b2 in questions(RELATIONS[relation])]
    forward = sum(top(offset(X, a2, a, b2), (a, a2, b2)) == b for a, a2, b2, b in qs) / len(qs)
    print(f"{relation:11} reversed accuracy {forward:.3f}")
