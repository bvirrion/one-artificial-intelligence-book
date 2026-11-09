import numpy as np

rng = np.random.default_rng(0)
logits = rng.normal(size=(256, 10))

looped = np.zeros_like(logits)
for b in range(logits.shape[0]):
    exps = np.exp(logits[b])
    looped[b] = exps / exps.sum()

exps = np.exp(logits)
probs = exps / exps.sum(axis=1, keepdims=True)

print("shapes", logits.shape, exps.sum(axis=1, keepdims=True).shape, probs.shape)
print("each row sums to 1:", np.allclose(probs.sum(axis=1), 1.0))
print("loop and array agree:", np.allclose(looped, probs))
