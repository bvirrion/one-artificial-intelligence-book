from year import USERS, replay

user, query, address = "Maren Lonie", "Please send the parcel to my address.", "11 Mill Lane"
for how in ("the endpoint of the last listing", "MemoryStore.delete"):
    store, _ = replay(until=321)
    store.recall(user, query, now=320)
    store.summary(user)
    if how == "MemoryStore.delete":
        store.delete(user, key="address")
    else:
        store.db.execute("DELETE FROM memories WHERE user = ? AND key = ?", (user, "address"))
    print(f"{how}: still in {store.holds(address, user)}")

store, _ = replay(supersede=True)  # a year, each new contact detail superseding the last
for u in USERS:
    store.summary(u.name)
deleted = found = superseded = 0
for u in USERS:
    rows = store.db.execute("SELECT text, live FROM memories WHERE user = ? AND key IN"
                            " ('phone', 'email', 'address', 'family')", (u.name,)).fetchall()
    for key in ("phone", "email", "address", "family"):
        deleted += store.delete(u.name, key=key)
    found += sum(bool(store.holds(text, u.name)) for text, _ in rows)
    superseded += sum(not live for _, live in rows)
print(f"{deleted} contact memories of {len(USERS)} users deleted, {superseded} of them"
      f" superseded; still found in some store: {found}")
