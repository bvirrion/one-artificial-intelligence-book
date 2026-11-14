"""Exercise 8: a cap of n memories a user, the oldest deleted first, saving everything."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.memory import MemoryStore, StandInExtractor, answer  # noqa: E402
from year import TURNS, USERS, score  # noqa: E402

extractor = StandInExtractor()
for cap in (5, 10, 20, 40, None):
    store, graded = MemoryStore(), []
    for user in USERS:
        for t in TURNS[user.name]:
            if t.kind == "request":
                found = store.recall(user.name, t.text, 3, now=t.day)
                changed = len([d for d, _ in user.history[t.attr] if d <= t.day]) > 1
                graded.append((user.name, t.day, t.attr, answer(found, t.attr) == t.value,
                               changed))
            p = extractor.propose(t)
            if p:
                store.write(user.name, p[0], t.day, f"turn {t.n}", p[1])
                ids = [i for (i,) in store.db.execute(
                    "SELECT id FROM memories WHERE user = ? ORDER BY id", (user.name,))]
                for i in ids[:-cap] if cap else []:
                    store.delete(user.name, id=i)
    fixed, moved, _, _ = score(graded)
    print(f"cap {str(cap):4}: rows {store.count():5}; never changed {fixed:.3f},"
          f" changed {moved:.3f}")
