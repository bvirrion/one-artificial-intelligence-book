import resource

import numpy as np

resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))

N = 1_000_000
pred = np.zeros((N, 1))
y = np.zeros(N)
print("pred", pred.shape, "y", y.shape, "broadcast to", np.broadcast_shapes(pred.shape, y.shape))
err = pred - y
