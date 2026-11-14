"""A year of the 50 users replayed into a store, every request graded on the way."""
from lab.memory import MemoryStore, StandInExtractor, answer, keep, sessions, users

USERS = users(50)
TURNS = {u.name: sessions(u) for u in USERS}


def replay(rule=False, supersede=False, k=3, half_life=None, extractor=None, until=365,
           weight=1.0):
    """The store, and for each request (user, day, attr, right, changed): right when the
    first recalled memory that states attr gives today's value; changed: the fact has changed.
    rule: write only what the write policy keeps."""
    extractor = extractor or StandInExtractor()
    store, graded = MemoryStore(), []
    for user in USERS:
        for t in TURNS[user.name]:
            if t.day >= until:
                break
            if t.kind == "request":
                found = store.recall(user.name, t.text, k, t.day, half_life, weight)
                changed = len([d for d, _ in user.history[t.attr] if d <= t.day]) > 1
                graded.append((user.name, t.day, t.attr, answer(found, t.attr) == t.value,
                               changed))
            p = extractor.propose(t)
            if p and (keep(*p) or not rule):
                store.write(user.name, p[0], t.day, f"turn {t.n}", p[1], supersede)
    return store, graded


def score(graded, since=60):
    """Share right on facts never changed and on changed facts, from day since on."""
    fixed = [r for _, d, _, r, c in graded if d >= since and not c]
    moved = [r for _, d, _, r, c in graded if d >= since and c]
    return sum(fixed) / len(fixed), sum(moved) / len(moved), len(fixed), len(moved)
