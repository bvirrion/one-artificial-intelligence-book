from collections import OrderedDict


class PrefixCache:
    """KV blocks shared by requests with a common prefix. A full block is named
    by its tokens and its parent's name, so it is reused only when everything
    before it matches. Unused blocks stay cached; the oldest is evicted first."""

    def __init__(self, num_blocks, block_size):
        self.bs, self.free, self.by_key, self.key, self.refs, self.idle = (
            block_size, list(range(num_blocks)), {}, {}, {}, OrderedDict())

    def acquire(self, tokens):
        """(tokens to prefill, block ids); all or nothing: MemoryError if short."""
        keys, parent = [], None
        for i in range(0, len(tokens) - self.bs + 1, self.bs):  # the full blocks
            keys.append(parent := (parent, tuple(tokens[i:i + self.bs])))
        hits = {self.by_key[k] for k in keys if k in self.by_key}
        if len(keys) - len(hits) > len(self.free) + len(self.idle.keys() - hits):
            raise MemoryError("every block is in use")
        self.idle = OrderedDict((b, 1) for b in self.idle if b not in hits)
        blocks = []
        for key in keys:
            if (b := self.by_key.get(key)) is None:
                b = self.free.pop() if self.free else self._evict()
                self.by_key[key], self.key[b], self.refs[b] = b, key, 0
            self.refs[b] += 1
            blocks.append(b)
        return len(tokens) - self.bs * len(hits), blocks

    def release(self, blocks):
        for b in blocks:
            self.refs[b] -= 1
            if self.refs[b] == 0:
                self.idle[b] = 1

    def _evict(self):
        b = self.idle.popitem(last=False)[0]
        del self.by_key[self.key.pop(b)]
        return b
