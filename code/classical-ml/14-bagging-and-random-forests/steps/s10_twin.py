import numpy as np
from s08_impurity_importance import fitted, table
from s09_permutation import permuted_drop

(Xa, ya), (Xb, yb) = table(), table(seed=1)
for title, A, B in (("alone", Xa, Xb), ("with a copy", np.c_[Xa, Xa[:, 0]], np.c_[Xb, Xb[:, 0]])):
    forest = fitted(A, ya)
    imp, (drop, _) = forest.feature_importances_, permuted_drop(forest, B, yb)
    print(f"{title}: strong column, impurity {imp[0]:.3f}, permutation {drop[0]:.3f}")
    if A.shape[1] > Xa.shape[1]:
        print(f"{'':13s}its copy, impurity {imp[-1]:.3f}, permutation {drop[-1]:.3f}")
    print(f"{'':13s}held-out accuracy {forest.score(B, yb):.3f}")
