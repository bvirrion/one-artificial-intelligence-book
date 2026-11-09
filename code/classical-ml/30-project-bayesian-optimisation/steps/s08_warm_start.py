import numpy as np
from s01_objective import objective
from s02_random import random_search
from s03_surrogate import Surrogate

if __name__ == "__main__":
    U_random, v_random = random_search(0)  # the 40 tries of Stage 1, already paid for
    U_start = np.random.default_rng(0).random((8, 4))  # the loop's own start, from the same seed
    U = np.vstack([U_random, U_start])
    v = np.concatenate([v_random, [objective(u) for u in U_start]])
    print(f"warm start: {len(U)} tries, {len(U) - len(np.unique(U, axis=0))} of them repeated")
    gp = Surrogate(U, v)
    print(f"surrogate fitted: length-scale {gp.length}, noise {gp.noise}")
