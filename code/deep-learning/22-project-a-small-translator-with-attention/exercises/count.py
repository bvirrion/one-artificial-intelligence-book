"""Exercise 1: how many sentences of each length, and how many repeats two calls should share."""
from lab.toylang import ADJECTIVES, NOUNS, VERBS

N, A, V = len(NOUNS), len(ADJECTIVES), len(VERBS)
bare, adjective = 2 * N, 2 * A * N  # noun phrases without and with an adjective (a / some)
p_bare, p_adjective = 0.5 / bare, 0.5 / adjective  # each phrase's probability, as make_pairs draws
counts = {5: bare * V * bare, 6: 2 * bare * V * adjective, 7: adjective * V * adjective}
probs = {5: p_bare**2 / V, 6: p_bare * p_adjective / V, 7: p_adjective**2 / V}
for words in (5, 6, 7):
    print(f"{words} words: {counts[words]:6d} sentences, each drawn with probability"
          f" {0.7 * probs[words]:.3g} (one clause)")
one = sum(counts.values())
print(f"one clause: {one} sentences; two clauses: {one * one:.4g}")
draws = 20_000
expected = {w: 1_000 * 0.7 * counts[w] * probs[w] * (1 - (1 - 0.7 * probs[w]) ** draws) for w in counts}
for words in (5, 6, 7):
    print(f"expected repeats among 1,000 test sentences, {words} words: {expected[words]:.0f}")
print(f"expected in all: {sum(expected.values()):.0f}")
