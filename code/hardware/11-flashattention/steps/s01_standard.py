"""Standard attention for one head, as three steps that each go through memory: S = Q K^T,
P = softmax(S), O = P V. S and P are T x T. Then the elements each step reads and writes,
by formula, for T = 4,096 and d = 64, at 2 bytes an element (float16 or bfloat16)."""
import numpy as np


def attention(q, k, v):
    s = q @ k.T * q.shape[1] ** -0.5           # T x T, written out
    p = np.exp(s - s.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)          # T x T, written out
    return p @ v


def standard_traffic(T, d):
    """Elements read and written by the three steps, each reading its inputs once."""
    scores = 2 * T * d + T * T                 # read Q and K, write S
    softmax = T * T + T * T                    # read S, write P
    output = T * T + T * d + T * d             # read P and V, write O
    return scores, softmax, output


if __name__ == "__main__":
    g = np.random.default_rng(0)
    q, k, v = (g.standard_normal((256, 32), dtype=np.float32) for _ in range(3))
    print("output:", attention(q, k, v).shape, attention(q, k, v).dtype)
    T, d = 4096, 64
    steps = standard_traffic(T, d)
    for name, n in zip(("S = Q K^T", "P = softmax(S)", "O = P V"), steps, strict=True):
        print(f"{name:15s}: {n:11,d} elements, {2 * n / 2**20:6.1f} MiB")
    total = sum(steps)
    print(f"total          : {total:11,d} elements, {2 * total / 2**20:6.1f} MiB;"
          f" the T x T matrices are {4 * T * T / total:.1%} of it")
