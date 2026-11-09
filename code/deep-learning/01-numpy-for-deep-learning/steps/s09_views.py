import numpy as np

x = np.arange(24.0).reshape(4, 6)
cases = {
    "x[1:3]": x[1:3],
    "x[:, 2]": x[:, 2],
    "x.T": x.T,
    "x.reshape(6, 4)": x.reshape(6, 4),
    "x.ravel()": x.ravel(),
    "x.T.ravel()": x.T.ravel(),
    "x.flatten()": x.flatten(),
    "x[x > 10]": x[x > 10],
    "x[[0, 2]]": x[[0, 2]],
    "x + 0": x + 0,
    "x.astype('float32')": x.astype("float32"),
    "np.asarray(x)": np.asarray(x),
}
for name, y in cases.items():
    print(f"{name:22s} {'view' if np.shares_memory(x, y) else 'copy'}")
