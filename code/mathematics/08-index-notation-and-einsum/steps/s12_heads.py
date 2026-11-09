"""Split a width into heads: the reshape that scrambles, and the line that does not."""
import numpy as np
from einops import rearrange

# 1 sentence, 3 tokens, width 8. Each entry spells out its token (tens) and its position (units).
x = np.array([[[10 * t + d for d in range(8)] for t in range(3)]], dtype=int)
print("x:", x.shape, " token 1:", x[0, 1])

naive = x.reshape(1, 2, 3, 4)
print("naive reshape (b, h, t, e), head 0:\n", naive[0, 0])
print("does head 0's token t come from token t?", all((naive[0, 0, t] // 10 == t).all() for t in range(3)))

good = rearrange(x, "b t (h e) -> b h t e", h=2)
print("rearrange (b, h, t, e), head 0:\n", good[0, 0])
print("does head 0's token t come from token t?", all((good[0, 0, t] // 10 == t).all() for t in range(3)))
print("same as reshape, then transpose:", np.array_equal(good, x.reshape(1, 3, 2, 4).transpose(0, 2, 1, 3)))
