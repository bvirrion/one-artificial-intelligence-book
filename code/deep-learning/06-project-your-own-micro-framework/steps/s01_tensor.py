import numpy as np
from lab.micro import Tensor

rng = np.random.default_rng(0)
a0, b0 = rng.normal(size=(3, 2)), rng.normal(size=(2, 4))
c0 = rng.normal(size=(4,))


def program(a, b, c):
    return ((a @ b + c).relu().exp().mean()).log()


a, b, c = Tensor(a0), Tensor(b0), Tensor(c0)
y = program(a, b, c)
y.backward()
print("type of the numbers:", y.data.dtype)

h, worst = 1e-6, 0.0
for t, arrays in ((a, 0), (b, 1), (c, 2)):
    for i in np.ndindex(t.shape):
        up, down = [a0.copy(), b0.copy(), c0.copy()], [a0.copy(), b0.copy(), c0.copy()]
        up[arrays][i] += h
        down[arrays][i] -= h
        num = (program(*map(Tensor, up)).data - program(*map(Tensor, down)).data) / (2 * h)
        worst = max(worst, abs(num - t.grad[i]))
print(f"largest difference from a finite difference: {worst:.1e}")
