"""Exercise 7: a backup taken before a deletion, restored after it, and a log of deletions
replayed after the restore."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import sqlite3  # noqa: E402

from year import replay  # noqa: E402

user, address = "Maren Lonie", "11 Mill Lane"
store, _ = replay(until=321)
backup = sqlite3.connect(":memory:")
store.db.commit()
store.db.backup(backup)  # the nightly copy, day 320
log = [(user, "address")]  # what was asked to be forgotten, and nothing else
for u, key in log:
    store.delete(u, key=key)
print("after the deletion:", store.holds(address, user))
store.db.commit()
backup.backup(store.db)  # a failure on day 330: the table is restored from the copy
print("after the restore:", store.holds(address, user))
for u, key in log:
    store.delete(u, key=key)
print("after replaying the log:", store.holds(address, user))
