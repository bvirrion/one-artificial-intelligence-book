"""Exercise 7: how many items the loader processes have fetched beyond the ones the training loop has taken."""
import multiprocessing
import time

from torch.utils.data import DataLoader, Dataset


class Counted(Dataset):
    """Every fetch adds one to a counter the loader processes share with the training loop."""

    def __init__(self, n, fetched):
        self.n, self.fetched = n, fetched

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        with self.fetched.get_lock():
            self.fetched.value += 1
        return i


print("loader processes   prefetch_factor   items fetched ahead of the loop, steps 10 to 29")
for workers, factor in ((1, 2), (3, 2), (3, 4)):
    fetched = multiprocessing.Value("i", 0)
    loader = DataLoader(Counted(60, fetched), batch_size=None, num_workers=workers, prefetch_factor=factor)
    ahead = []
    for taken, _ in enumerate(loader, start=1):
        time.sleep(0.02)  # a training step, long beside a fetch
        if 10 <= taken < 30:
            ahead.append(fetched.value - taken)
    print(f"{workers:16d}   {factor:15d}   {sorted(set(ahead))}")
