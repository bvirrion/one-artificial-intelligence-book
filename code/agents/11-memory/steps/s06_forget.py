import textwrap

from year import replay

store, _ = replay(until=321)  # everything saved, to 17 November
user, query = "Maren Lonie", "Please send the parcel to my address."
print("before:", [m.text for m in store.recall(user, query, now=320)])
print(textwrap.fill("summary: " + store.summary(user), 88))


def forget(user, key):
    """The endpoint behind "forget my address": it deletes the rows."""
    store.db.execute("DELETE FROM memories WHERE user = ? AND key = ?", (user, key))


forget(user, "address")
left = store.db.execute("SELECT COUNT(*) FROM memories WHERE user = ?"
                        " AND key = 'address'", (user,)).fetchone()[0]
print(f"rows with her address in the table: {left}")
print("after, a day later:", [m.text for m in store.recall(user, query, now=321)])
