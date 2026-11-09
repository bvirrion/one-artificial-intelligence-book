import multiprocessing as mp
import tempfile

from lab.objectstore import LocalObjectStore

WRITERS, ROUNDS, LATENCY = 4, 20, 0.005


def check_then_put(store, key, data):
    """Look, then write: two writers can both look before either writes."""
    if store.list(key):
        return False
    store.put(key, data)
    return True


def claim(root, key, rank, how, start, won):
    """One writer: wait for the others, then try to create `key`; count a win."""
    store = LocalObjectStore(root, latency=LATENCY)
    start.wait()
    if how(store, key, f"rank {rank}".encode()):
        with won.get_lock():
            won.value += 1


print("lab.objectstore: a stand-in over a local directory, 5 ms injected per request")
ctx = mp.get_context("fork")
for name, how in (("check, then put", check_then_put), ("put_if_absent", LocalObjectStore.put_if_absent)):
    winners = []
    with tempfile.TemporaryDirectory() as root:
        for round_ in range(ROUNDS):
            start, won = ctx.Barrier(WRITERS), ctx.Value("i", 0)
            procs = [ctx.Process(target=claim, args=(root, f"ckpt/{round_}/COMMIT", r, how, start, won))
                     for r in range(WRITERS)]
            for p in procs:
                p.start()
            for p in procs:
                p.join()
            winners.append(won.value)
    print(f"{name:15s}: writers that believed they created the key, per round: {sorted(set(winners))}; "
          f"rounds with exactly one: {winners.count(1)} of {ROUNDS}")
