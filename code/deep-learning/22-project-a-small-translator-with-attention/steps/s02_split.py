from collections import Counter

from lab.toylang import make_pairs, roles

HELD_OUT = {("fox", "subject"), ("queen", "object")}  # roles that no training sentence shows


def splits(n_test=1_000):
    """Training pairs without the held-out roles, then two test sets from one pool.

    Neither test set holds a training sentence; the compositional one has a held-out role in
    every sentence, the random one in none.
    """
    train = make_pairs(20_000, seed=0, max_words=15, held_out=HELD_OUT)
    seen = {tuple(source) for source, _ in train}
    pool = make_pairs(30_000, seed=2, max_words=15)
    pool = [pair for pair in pool if tuple(pair[0]) not in seen]
    random_test = [pair for pair in pool if not set(roles(pair[0])) & HELD_OUT]
    compositional = [pair for pair in pool if set(roles(pair[0])) & HELD_OUT]
    return train, random_test[:n_test], compositional[:n_test]


if __name__ == "__main__":
    train, random_test, compositional = splits()
    seen = Counter(role for source, _ in train for role in roles(source))
    for noun in ("fox", "queen"):
        subject, obj = seen[noun, "subject"], seen[noun, "object"]
        print(f"{noun:5s} in training: subject {subject:4d}, object {obj:4d}")
    for name, pairs in (("training", train), ("random test", random_test),
                        ("compositional test", compositional)):
        two = sum("because" in source for source, _ in pairs)
        print(f"{name:18s}: {len(pairs):5d} pairs, {two / len(pairs):.0%} with two clauses")
    for source, target in compositional[:2]:
        print(" ".join(source))
        print("   ->", " ".join(target))
