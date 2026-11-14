from lab.agent import count_tokens
from year import USERS, replay

print("policy                    to day  rows  live  tokens a user   right  right, changed")
for name, rule, supersede in (("everything, append", False, False),
                              ("write policy, supersede", True, True)):
    for start, end in ((0, 91), (91, 182), (182, 274), (274, 365)):
        store, graded = replay(rule=rule, supersede=supersede, until=end)
        live = store.db.execute("SELECT text FROM memories WHERE live = 1").fetchall()
        tokens = sum(count_tokens(t) for (t,) in live) / len(USERS)
        now = [(r, c) for _, d, _, r, c in graded if d >= start]
        moved = [r for r, c in now if c]
        print(f"{name:25} {end:6} {store.count():5} {len(live):5} {tokens:8.0f}"
              f"      {sum(r for r, _ in now) / len(now):.3f}  {sum(moved) / len(moved):.3f}")
