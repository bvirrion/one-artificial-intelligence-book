def shard_stats(x):
    """Count, mean and sum of squared deviations of each feature of one shard."""
    mu = x.mean(0)
    return len(x), mu, ((x - mu) ** 2).sum(0)


def merge_stats(a, b):
    """Combine two shards' statistics exactly, with no sum of squares of raw
    values (Chan, Golub and LeVeque's pairwise update)."""
    na, ma, sa = a
    nb, mb, sb = b
    n = na + nb
    delta = mb - ma
    return n, ma + delta * nb / n, sa + sb + delta**2 * na * nb / n


def global_mean_var(shards):
    """The batch mean and biased variance batch norm would use on all rows."""
    stats = shard_stats(shards[0])
    for x in shards[1:]:
        stats = merge_stats(stats, shard_stats(x))
    n, mu, ss = stats
    return mu, ss / n
