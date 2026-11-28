from collections import deque


def round_robin(*shards):
    """One item from each shard iterator in turn, skipping shards as they run
    out, until all are exhausted. Lazy: never reads ahead."""
    live = deque(iter(s) for s in shards)
    while live:
        it = live.popleft()
        try:
            item = next(it)
        except StopIteration:
            continue  # this shard is done; the others go on
        live.append(it)
        yield item
