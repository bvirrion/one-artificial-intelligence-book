"""Which positions the transformer's prediction depends on: each test history with the
item at one lag replaced by a random training item, against where block 2 attends."""
import numpy as np
import skit as K

rng = np.random.default_rng(0)
base = K.judge(K.scores(K.model, K.history))[0]
print(f"recall at 10 with every item in place: {base:.4f}")
print("lag (0 = the last item)   recall at 10 with that item replaced   drop")
for lag in range(K.history.shape[1]):
    hist = K.history.copy()
    hist[:, -1 - lag] = rng.choice(K.vocab.items, len(hist))
    r = K.judge(K.scores(K.model, hist))[0]
    print(f"{lag:23d} {r:38.4f} {base - r:6.4f}")
