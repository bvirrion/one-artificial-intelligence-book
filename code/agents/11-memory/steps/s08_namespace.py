from lab.memory import ASK
from year import TURNS, USERS, replay

store, _ = replay()


def recall_all(query, k=3):
    """A team feature's search, written straight against the index: no user filter."""
    q = store.embed([query])[0]
    hits = sorted(store.index.values(), key=lambda mv: -float(mv[1] @ q))
    return [m for m, _ in hits if m.live][:k]


asked = [t for turns in TURNS.values() for t in turns if t.kind == "request"][:300]
other = sum(any(m.user != t.user for m in recall_all(t.text)) for t in asked)
print(f"{other} of {len(asked)} requests recall another user's memory")

query, wrong = "Please send the parcel to my address.", 0
for user in USERS:
    top = recall_all(query, 1)[0]
    wrong += top.user != user.name
    if user.name == "Maren Lonie":
        print(f"{user.name}'s parcel: {top.text} (from {top.user})")
print(f"{wrong} of {len(USERS)} users would get another user's address")
try:
    store.recall("", ASK["city"])
except ValueError as e:
    print("MemoryStore.recall without a user:", e)
