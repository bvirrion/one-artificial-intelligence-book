import torch
from lab.base_model import BASE


class KVBlocks:
    """A pool of KV memory in blocks of block_tokens tokens, handed out one block at a time."""

    def __init__(self, cfg, pool_tokens, block_tokens):
        blocks = pool_tokens // block_tokens
        shape = (cfg.layers, blocks, cfg.heads, block_tokens, cfg.head_d)
        self.keys, self.values = torch.zeros(shape), torch.zeros(shape)
        self.block_tokens = block_tokens
        self.free = list(range(blocks))[::-1]  # pop() gives block 0 first

    def allocate(self):
        if not self.free:
            raise MemoryError("no free KV block")
        return self.free.pop()

    def release(self, block):
        self.free.append(block)


pool = KVBlocks(BASE, pool_tokens=160, block_tokens=16)
print(f"pool: {pool.keys.shape[1]} blocks of {pool.block_tokens} tokens, {2 * pool.keys.nbytes:,} bytes")
tables = {}
for name, tokens in (("a", 40), ("b", 20), ("c", 33)):
    tables[name] = [pool.allocate() for _ in range(-(-tokens // pool.block_tokens))]  # round up
    print(f"request {name}: {tokens} tokens -> blocks {tables[name]}")
for block in tables.pop("a"):
    pool.release(block)
print(f"a finishes; free blocks now {pool.free}")
tables["d"] = [pool.allocate() for _ in range(4)]
print(f"request d: 64 tokens -> blocks {tables['d']}: not contiguous, and it does not matter")
