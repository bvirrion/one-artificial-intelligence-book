"""IPW with a wrong examination curve: 1 / k**eta for the wrong eta (the simulator's is 1)."""
import numpy as np
import rkit as K

print("eta    weight at 10   nDCG at 10")
for eta in (0.0, 0.5, 1.0, 1.5, 2.0):
    K.propensity = K.examination(np.arange(K.PAGE), eta)
    print(f"{eta:3.1f} {1 / K.propensity[-1]:15.1f} {K.ndcg(K.scored(K.ipw())):12.4f}")
