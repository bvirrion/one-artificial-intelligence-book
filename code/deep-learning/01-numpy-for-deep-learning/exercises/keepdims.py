"""Exercise 4: softmax without keepdims, on a batch that is not square and on one that is."""
import numpy as np

rng = np.random.default_rng(0)
for shape in ((256, 10), (10, 10)):
    logits = rng.normal(size=shape)
    exps = np.exp(logits)
    try:
        probs = exps / exps.sum(axis=1)
    except ValueError as err:
        print(shape, "ValueError:", err)
        continue
    print(shape, "no error; row sums", probs.sum(axis=1)[:3].round(3), "column sums", probs.sum(axis=0)[:3].round(3))
    right = exps / exps.sum(axis=1, keepdims=True)
    print("  largest gap to the right answer", np.abs(probs - right).max().round(3))
