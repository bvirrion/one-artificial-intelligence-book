"""Exercise 5: a deletion that removes only the live rows, under supersession: what is left of
the users' old contact details."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from year import USERS, replay  # noqa: E402

KINDS = ("phone", "email", "address", "family")
store, _ = replay(supersede=True)
q = "SELECT text, live FROM memories WHERE user = ? AND key = ?"
rows = [(u.name, k, t, live) for u in USERS for k in KINDS
        for t, live in store.db.execute(q, (u.name, k))]
print(f"{len(rows)} contact rows, {sum(not r[3] for r in rows)} superseded,"
      f" {len({(r[0], r[1]) for r in rows})} user and kind pairs")
for u in USERS:  # the wrong deletion: the live row of each kind
    store.db.execute("DELETE FROM memories WHERE user = ? AND live = 1 AND key IN"
                     " ('phone', 'email', 'address', 'family')", (u.name,))
left = store.db.execute("SELECT user, live FROM memories WHERE key IN"
                       " ('phone', 'email', 'address', 'family')").fetchall()
print(f"after deleting the live rows: {len(left)} rows left in the table, for"
      f" {len({u for u, _ in left})} users, {sum(live for _, live in left)} of them live")
