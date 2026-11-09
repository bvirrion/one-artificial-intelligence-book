"""Exercise 7: drop-column importance, refitting without each column, alone and with a copy of the strong one."""
import numpy as np
from s08_impurity_importance import fitted, table


def drop_column(A, ya, B, yb):
    base = fitted(A, ya).score(B, yb)
    return base, [base - fitted(np.delete(A, j, 1), ya).score(np.delete(B, j, 1), yb) for j in range(A.shape[1])]


def main():
    (Xa, ya), (Xb, yb) = table(), table(seed=1)
    alone = drop_column(Xa, ya, Xb, yb)
    twin = drop_column(np.c_[Xa, Xa[:, 0]], ya, np.c_[Xb, Xb[:, 0]], yb)
    return alone, twin


if __name__ == "__main__":
    (base, drops), (base2, drops2) = main()
    print(f"alone: base {base:.3f}, drops", [round(d, 3) for d in drops])
    print(f"twin:  base {base2:.3f}, drops", [round(d, 3) for d in drops2])
