from iv_rank_sampler import rank_indices


class ResumableSampler:
    """Batches of this rank's indices, epoch after epoch; state() and
    load_state() let a restarted job continue with the next batch."""

    def __init__(self, n, world, rank, batch, seed):
        self.args, self.batch = (n, world, rank), batch
        self.seed, self.epoch, self.next_batch = seed, 0, 0

    def __iter__(self):
        while True:
            idx = rank_indices(*self.args, self.epoch, self.seed)
            while self.next_batch < len(idx) // self.batch:
                i = self.next_batch * self.batch
                self.next_batch += 1  # before the yield: state() names the next one
                yield idx[i:i + self.batch]
            self.epoch, self.next_batch = self.epoch + 1, 0

    def state(self):
        return {"epoch": self.epoch, "next_batch": self.next_batch}

    def load_state(self, state):
        self.epoch, self.next_batch = state["epoch"], state["next_batch"]
