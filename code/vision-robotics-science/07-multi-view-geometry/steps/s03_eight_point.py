"""The eight-point algorithm on exact matches: each match gives one linear equation in the
nine entries of E; the null vector of the stacked equations, made rank 2, is E up to
scale."""
import numpy as np
from geometry import K, eight_point, essential, homogeneous, relative, two_views

v = two_views(noise=0.0)
Ki = np.linalg.inv(K)
x1, x2 = homogeneous(v.uv1) @ Ki.T, homogeneous(v.uv2) @ Ki.T
E = eight_point(x1[:, :2], x2[:, :2], normalise=False)
true = essential(*relative(*v.cams))
true = true / np.linalg.norm(true)
gap = min(np.linalg.norm(E - true), np.linalg.norm(E + true))
print(f"from {len(x1)} exact matches: |E - E_true| = {gap:.1e} after scaling both to norm 1")
print(f"singular values of E: {np.round(np.linalg.svd(E)[1], 4).tolist()}")
