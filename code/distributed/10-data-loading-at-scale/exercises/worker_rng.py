"""Exercise 6: random augmentation in three loader processes, a numpy Generator made in __init__, then per process."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info


class Crops(Dataset):
    """Item i is a random offset into window i, as a cropping augmentation would draw it."""

    def __init__(self, n):
        self.n, self.rng = n, np.random.default_rng(0)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return i, get_worker_info().id, int(self.rng.integers(0, 1_000_000))


def per_process(_):
    """Give each loader process its own Generator, from the seed PyTorch gave that process."""
    info = get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed)


for name, init in (("Generator made in __init__", None), ("Generator made per process", per_process)):
    loader = DataLoader(Crops(9), batch_size=None, num_workers=3, worker_init_fn=init,
                        generator=torch.Generator().manual_seed(0))
    items = list(loader)
    print(f"{name}: {len({d for _, _, d in items})} distinct offsets in {len(items)} items")
    for i, worker, draw in items[:6]:
        print(f"  item {i} from process {worker}: offset {draw:,d}")
