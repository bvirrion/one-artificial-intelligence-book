import numpy as np
from s01_lloyd import assign, blobs, lloyd

X, _ = blobs()
start = np.array([[0.0, 0.0], [5.0, 1.0], [2.0, 5.0], [40.0, 40.0]])  # a fourth centre typed in the wrong units
centres, labels, history = lloyd(X, start, iters=20)  # bounded: this run would never converge
print(f"iterations run: {len(history)} of the limit of 20")
print("points per cluster:", np.bincount(labels, minlength=4).tolist())
print("inertia per iteration:", [round(h, 1) for h in history])
print("centres:", np.round(centres, 2).tolist())


def lloyd_fixed(X, centres, iters=100):
    """As lloyd, but a centre left with no points moves to the point farthest from its own centre."""
    for _ in range(iters):
        labels, inertia = assign(X, centres)
        d = ((X - centres[labels]) ** 2).sum(1)
        new = []
        for k in range(len(centres)):
            new.append(X[labels == k].mean(0) if np.any(labels == k) else X[d.argmax()])
        new = np.array(new)
        if np.array_equal(new, centres):
            break
        centres = new
    return centres, labels, inertia


centres, labels, inertia = lloyd_fixed(X, start)
print(f"with the fix: points per cluster {np.bincount(labels, minlength=4).tolist()}, inertia {inertia:.1f}")
