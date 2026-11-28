import numpy as np


def rank_indices(n, world, rank, epoch, seed):
    """This rank's sample indices for one epoch. Every rank draws the same
    permutation (seeded by seed and epoch), padded by wrapping round to a
    multiple of world, and takes every world-th index from position rank."""
    order = np.random.default_rng([seed, epoch]).permutation(n)
    per_rank = -(-n // world)  # the ceiling: every rank gets the same count
    order = np.resize(order, per_rank * world)  # repeats the first few samples
    return order[rank::world]
