import numpy as np


def padded_batches(indices, world, batch):
    """indices split into [step, rank, row] so that every rank runs the same
    number of steps; the missing rows hold index 0 with weight 0."""
    steps = -(-len(indices) // (world * batch))
    idx = np.zeros(steps * world * batch, dtype=np.int64)
    weight = np.zeros(steps * world * batch)
    idx[:len(indices)], weight[:len(indices)] = indices, 1.0
    shape = (steps, world, batch)
    return idx.reshape(shape), weight.reshape(shape)


def global_mean(losses, weights):
    """The step's mean loss over real rows: all-reduce the two sums, then divide."""
    return (losses * weights).sum() / weights.sum()
