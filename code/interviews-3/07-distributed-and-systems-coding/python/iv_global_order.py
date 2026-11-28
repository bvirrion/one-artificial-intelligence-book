import numpy as np


class GlobalOrder:
    """One global order of samples, cut into global batches of G; rank r of a
    world of W takes rows r, r + W, ... of each. The only state is the global
    step, so a run saved at one world size resumes at any W dividing G."""

    def __init__(self, n, G, seed):
        self.n, self.G, self.seed, self.step = n, G, seed, 0

    def global_batch(self, step):
        epoch, b = divmod(step, self.n // self.G)
        order = np.random.default_rng([self.seed, epoch]).permutation(self.n)
        return order[b * self.G:(b + 1) * self.G]

    def local(self, rank, world):
        if self.G % world:
            raise ValueError("the world size must divide the global batch")
        return self.global_batch(self.step)[rank::world]

    def state(self):
        return {"step": self.step}
