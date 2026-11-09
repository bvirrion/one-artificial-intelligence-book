import numpy as np

a = np.array([2.0, 1.0])
b = np.array([-1.0, 2.0])
print("a @ b:", a @ b)

u = np.array([1.0, 1.0, 0.0, 0.0])
v = np.array([0.0, 0.0, 3.0, -1.0])
print("u @ v:", u @ v, "Pythagoras:", np.linalg.norm(u + v) ** 2,
      np.linalg.norm(u) ** 2 + np.linalg.norm(v) ** 2)

a = np.array([3.0, 1.0])
b = np.array([2.0, 0.0])
b_hat = b / np.linalg.norm(b)
shadow = (a @ b_hat) * b_hat
print("projection of a on b:", shadow)
print("what is left:", a - shadow, "dot with b:", (a - shadow) @ b)

big = a * 1e3
print("a and 1000 a, dot with b:", a @ b, big @ b)
print("the same angle:", a @ b / (np.linalg.norm(a) * np.linalg.norm(b)),
      big @ b / (np.linalg.norm(big) * np.linalg.norm(b)))
