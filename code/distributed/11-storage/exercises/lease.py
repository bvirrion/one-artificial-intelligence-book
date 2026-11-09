"""Exercise 5: one writer chosen with put_if_absent, a writer that dies holding it, and a takeover that races."""
import json
import tempfile

from lab.objectstore import LocalObjectStore


def claim(store, who, now):
    return store.put_if_absent("lease", json.dumps({"holder": who, "at": now}).encode())


def stale(store, now, limit):
    return now - json.loads(store.get("lease"))["at"] > limit


print("lab.objectstore: a stand-in over a local directory; times are simulated seconds")
with tempfile.TemporaryDirectory() as root:
    store = LocalObjectStore(root)
    print(f"t=0: A claims: {claim(store, 'A', 0)}; B claims: {claim(store, 'B', 0)}")
    print(f"A dies holding the lease. t=100: B claims: {claim(store, 'B', 100)}")
    # The takeover rule: a lease older than 30 s may be deleted and claimed again. B and C both apply it.
    b_sees, c_sees = stale(store, 100, 30), stale(store, 100, 30)  # both read the old lease first
    store.delete("lease")  # B deletes A's lease
    b_won = claim(store, "B", 100)
    store.delete("lease")  # C deletes too: by now it is B's new lease
    c_won = claim(store, "C", 100)
    print(f"t=100: B and C both find the lease stale ({b_sees}, {c_sees}); B wins: {b_won}; C wins: {c_won}")
    print("holders who believe they hold the lease:", [w for w, won in (("B", b_won), ("C", c_won)) if won])
