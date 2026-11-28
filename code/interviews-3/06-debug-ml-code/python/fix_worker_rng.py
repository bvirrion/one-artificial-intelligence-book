import numpy as np
import torch


class Noisy(torch.utils.data.Dataset):
    """Each item gets a random augmentation draw (a noise seed, here returned)."""

    def __init__(self, n, seed):
        self.n, self.seed, self.epoch = n, seed, 0  # the loop sets epoch each epoch

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i])  # no state to copy
        return int(rng.integers(2 ** 31))
