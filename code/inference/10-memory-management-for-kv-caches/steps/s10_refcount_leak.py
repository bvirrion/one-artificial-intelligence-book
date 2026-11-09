from lab.base_model import BASE
from lab.paged import BlockPool, Sequence

pool = BlockPool(BASE, blocks=64, block_tokens=16)
TOKENS, CANCEL_EVERY = 50, 10  # every request holds 4 blocks; every tenth is cancelled by its client
held = -(-TOKENS // pool.block_tokens)
print(f"{pool.blocks} blocks, {held} per request, one request in {CANCEL_EVERY} cancelled and never released")
print(f"so the pool should run dry at request {CANCEL_EVERY * (pool.blocks // held) + 1}")
for n in range(1, 10_000):
    seq = Sequence(table=[pool.allocate() for _ in range(held)], length=TOKENS)
    if n % CANCEL_EVERY:
        seq.release(pool)  # a finished request hands its blocks back
    # a cancelled request's sequence is dropped here, and its blocks keep their count of one
    if n % 40 == 0:
        print(f"after request {n}: {len(pool.free)} blocks free")
