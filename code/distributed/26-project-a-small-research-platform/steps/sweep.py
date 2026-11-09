"""The chapter's helper: a sweep of three learning rates by three seeds, nine runs under a limit of four processes,
in a root the caller gives. Returns {learning rate: [run ids, by seed]}."""
from lab import researchkit

RATES, SEEDS = (0.004, 0.006, 0.008), (0, 1, 2)


def sweep(root, data=None, rates=RATES, seeds=SEEDS):
    queue = researchkit.Queue(root, max_procs=4)
    extra = {"data": str(data)} if data else {}
    ids = {lr: [queue.submit(None, lr=lr, seed=s, **extra) for s in seeds] for lr in rates}
    queue.run()
    return ids
