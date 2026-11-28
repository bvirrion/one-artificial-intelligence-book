import torch


def assign(sizes, slots):
    """Files to slots, largest first, each to the slot with the fewest samples
    so far (ties to the lowest slot). Returns each file's slot and the loads."""
    load, owner = [0] * slots, [None] * len(sizes)
    for f in sorted(range(len(sizes)), key=lambda f: -sizes[f]):
        s = min(range(slots), key=lambda s: (load[s], s))
        owner[f] = s
        load[s] += sizes[f]
    return owner, load


class FileStream(torch.utils.data.IterableDataset):
    """The samples of the files that belong to this (rank, loader worker)."""

    def __init__(self, files, rank, world):
        self.files, self.rank, self.world = files, rank, world

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        workers, wid = (info.num_workers, info.id) if info else (1, 0)
        owner, _ = assign([len(f) for f in self.files], self.world * workers)
        me = self.rank * workers + wid  # one slot per (rank, worker)
        for f, slot in zip(self.files, owner, strict=True):
            if slot == me:
                yield from f
