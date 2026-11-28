import numpy as np


class PagedKV:
    """A KV pool of fixed-size blocks shared by many sequences. Each sequence owns
    a table of block numbers, so its cache need not be contiguous."""

    def __init__(self, n_blocks, block, d):
        self.k = np.zeros((n_blocks, block, d))
        self.v = np.zeros((n_blocks, block, d))
        self.free = list(range(n_blocks))[::-1]  # pop() hands out block 0 first
        self.block, self.tables, self.lengths = block, {}, {}

    def append(self, seq, k, v):
        """Store one position's key and value at the end of sequence seq."""
        table, n = self.tables.get(seq, []), self.lengths.get(seq, 0)
        if n == len(table) * self.block:  # the last block is full, or there is none
            if not self.free:  # raise before recording anything for seq
                raise MemoryError("no free block")
            table.append(self.free.pop())
        self.tables[seq] = table
        b, off = table[n // self.block], n % self.block
        self.k[b, off], self.v[b, off] = k, v
        self.lengths[seq] = n + 1

    def gather(self, seq):
        """The sequence's keys and values in order, (n, d) each."""
        n, table = self.lengths[seq], self.tables[seq]
        return (self.k[table].reshape(-1, self.k.shape[-1])[:n],
                self.v[table].reshape(-1, self.v.shape[-1])[:n])

    def release(self, seq):
        self.free += self.tables.pop(seq)[::-1]
        del self.lengths[seq]
