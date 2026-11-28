"""The backward pass without S or P stored: the forward saved O and each row's logsumexp L, so
P = exp(S - L) can be recomputed tile by tile, and dV, dP, dS, dQ and dK accumulated from it.
Gradients checked against torch's autograd through standard attention, in float64."""
import numpy as np
import torch
from s04_tiled import flash


def flash_backward(q, k, v, o, lse, do, br, bc):
    T, d = q.shape
    dq, dk, dv = np.zeros_like(q), np.zeros_like(k), np.zeros_like(v)
    delta = (do * o).sum(axis=1)                       # rowsum(dO * O), one number a row
    for j in range(0, T, bc):
        kj, vj = k[j:j + bc], v[j:j + bc]
        for i in range(0, T, br):
            s = q[i:i + br] @ kj.T * d ** -0.5
            p = np.exp(s - lse[i:i + br, None])        # recomputed, never stored
            dv[j:j + bc] += p.T @ do[i:i + br]
            dp = do[i:i + br] @ vj.T
            ds = p * (dp - delta[i:i + br, None])      # the softmax's backward
            dq[i:i + br] += ds @ kj * d ** -0.5
            dk[j:j + bc] += ds.T @ q[i:i + br] * d ** -0.5
    return dq, dk, dv


if __name__ == "__main__":
    g = np.random.default_rng(0)
    q, k, v, do = (g.standard_normal((128, 32)) for _ in range(4))
    o, lse = flash(q, k, v, 32, 16)
    grads = flash_backward(q, k, v, o, lse, do, 32, 16)
    tq, tk, tv = (torch.tensor(x, requires_grad=True) for x in (q, k, v))
    ref = torch.softmax(tq @ tk.T / 32 ** 0.5, dim=1) @ tv
    ref.backward(torch.tensor(do))
    for name, mine, theirs in zip(("dQ", "dK", "dV"), grads, (tq.grad, tk.grad, tv.grad),
                                  strict=True):
        diff = np.abs(mine - theirs.numpy()).max()
        print(f"{name}: max |difference| from autograd {diff:.1e}")
    print(f"stored for the backward: O and L, {o.size + lse.size} numbers;"
          f" S and P would be {2 * 128 * 128}")
