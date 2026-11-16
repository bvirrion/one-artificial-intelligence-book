"""With no constraints, the quadratic program has a closed-form minimiser, u = -G^-1 F' x0,
linear in the state. With the Riccati solution as the terminal weight, its first row is the
LQR gain at every horizon; with no terminal weight, it is not."""
import numpy as np
from cartqp import A, B, Q, R, qp
from scipy.linalg import solve_discrete_are

P = solve_discrete_are(A, B, Q, R)
K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
print(f"LQR gain {K.round(4).ravel().tolist()}")
for H in (1, 5, 20):
    for name, terminal in (("Riccati", P), ("Q only", Q)):
        G, F, _, _ = qp(H, terminal)
        first = np.linalg.solve(G, F.T)[0]                   # u_0 = -first @ x0
        print(f"H = {H:2d}, terminal weight {name:>7}: first gain {first.round(4).tolist()}, "
              f"gap to LQR {np.abs(first - K[0]).max():.1e}")
