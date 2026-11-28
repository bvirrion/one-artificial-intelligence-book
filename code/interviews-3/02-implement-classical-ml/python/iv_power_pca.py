import numpy as np


def top_components(X, k, iters=5000, tol=1e-10, seed=0):
    """Top k principal directions (columns) by block power iteration.
    X^T X is never formed: each pass costs two products with X."""
    Xc = X - X.mean(0)
    rng = np.random.default_rng(seed)
    V, _ = np.linalg.qr(rng.normal(size=(X.shape[1], k)))
    it = 0
    while it < iters:
        it += 1
        W = Xc.T @ (Xc @ V)  # (X^T X) V in O(n d k)
        V_new, R = np.linalg.qr(W)  # re-orthonormalise, or all k collapse
        V_new *= np.sign(np.diag(R))  # fix QR's sign so the columns can settle
        moved = np.abs(V_new - V).max()
        V = V_new
        if moved < tol:
            break
    var = ((Xc @ V) ** 2).sum(0) / (len(X) - 1)  # variance along each direction
    return V, var, it
