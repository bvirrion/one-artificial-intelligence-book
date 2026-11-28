import numpy as np
import torch


class Noisy(torch.utils.data.Dataset):
    """Each item gets a random augmentation draw (a noise seed, here returned)."""

    def __init__(self, n, seed):
        self.n, self.rng = n, np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return int(self.rng.integers(2 ** 31))
