import numpy as np
from lab.base_model import BASE
from lab.trace import lengths

PER_TOKEN = 2 * BASE.layers * BASE.d * 4
final = np.array(lengths(1000, "chat", seed=1, block=2048)).sum(axis=1)

print("block  blocks/request  empty rows  table bytes  waste per request (bytes)")
for bt in (1, 4, 16, 64, 256, 2048):
    blocks = -(-final // bt)  # rounded up
    empty = blocks * bt - final  # the last block's unused rows
    table = 4 * blocks  # one int32 per block
    waste = empty * PER_TOKEN + table
    print(f"{bt:5} {blocks.mean():14.1f} {empty.mean():11.1f} {table.mean():12.0f} {waste.mean():12,.0f}"
          f"  ({waste.mean() / (final.mean() * PER_TOKEN):.1%} of the bytes used)")
