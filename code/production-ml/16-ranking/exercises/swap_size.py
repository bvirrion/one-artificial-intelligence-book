"""How many randomised requests the swap experiment needs."""
import numpy as np
import rkit as K

truth = K.examination(np.arange(K.PAGE))
print("requests   worst error   mean error   IPW nDCG at 10")
for n in (1_000, 2_000, 5_000, 20_000):
    p, _ = K.swap_experiment(n=n, seed=8)
    K.propensity = p  # what ipw() reads
    err = np.abs(p - truth)[1:]
    print(f"{n:8,d} {err.max():13.3f} {err.mean():12.3f} {K.ndcg(K.scored(K.ipw())):16.4f}")
