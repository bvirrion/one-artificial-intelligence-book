"""s07's 2-D launch (50 x 70 matrix, blocks of 32 x 8): which block and thread compute element
(37, 45), which warp of its block it is in, and how many threads of the grid have no element."""
import numpy as np
from lab.gpusim import Device

rows, cols, block = 50, 70, (32, 8)
grid = ((cols + block[0] - 1) // block[0], (rows + block[1] - 1) // block[1])
dev = Device()
who = dev.zeros((rows * cols, 4), dtype=np.int32)


def record(t, rows, cols, who):
    col = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    row = t.blockIdx.y * t.blockDim.y + t.threadIdx.y
    if row < rows and col < cols:
        k = row * cols + col
        who[k, 0], who[k, 1] = t.blockIdx.x, t.blockIdx.y
        who[k, 2], who[k, 3] = t.threadIdx.x, t.threadIdx.y


c = dev.launch(record, grid, block, rows, cols, who)
bx, by, tx, ty = dev.to_host(who)[37 * cols + 45]
linear = ty * block[0] + tx
print(f"element (37, 45): block ({bx}, {by}), thread ({tx}, {ty}), warp {linear // 32},"
      f" lane {linear % 32}")
print(f"threads launched {c.threads}, elements {rows * cols}, idle {c.threads - rows * cols}")
