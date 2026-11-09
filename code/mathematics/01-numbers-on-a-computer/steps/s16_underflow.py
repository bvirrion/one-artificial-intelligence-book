import numpy as np

p = 1e-4
print("product of 100, float64:", np.prod(np.full(100, p)))
print("sum of 100 logs:", np.sum(np.log(np.full(100, p))))
for dtype in (np.float64, np.float32):
    products = np.cumprod(np.full(100, p, dtype=dtype))
    print(dtype.__name__, "first zero at factor", np.argmax(products == 0) + 1)

a = np.sum(np.log(np.full(100, 1e-4)))
b = np.sum(np.log(np.full(100, 2e-4)))
print("products equal:", np.prod(np.full(100, 1e-4)) == np.prod(np.full(100, 2e-4)))
print("log ratio:", b - a)
