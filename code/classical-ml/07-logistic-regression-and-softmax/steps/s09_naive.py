import numpy as np

scores = np.array([[1000.0, 999.0, 0.0], [-1000.0, -999.0, -2000.0]])
naive = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
print("naive ", naive)
shifted = scores - scores.max(axis=1, keepdims=True)
stable = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
print("shifted", np.round(stable, 4))
