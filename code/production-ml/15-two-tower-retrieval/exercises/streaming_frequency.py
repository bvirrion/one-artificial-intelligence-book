"""Yi et al.'s streaming estimate of each item's sampling probability: the mean number of
steps between two batches that contain it, learned with rate alpha, one hash array."""
import numpy as np
import torch
import torch.nn.functional as F
import ttkit as K


def stream_estimate(batch=512, alpha=0.01, buckets=4_096, epochs=1, seed=0):
    """A[h]: the last step bucket h was seen; B[h]: the estimated gap. p = 1 / B."""
    A, B = np.zeros(buckets), np.full(buckets, 100.0)
    h = np.arange(K.N) * 7_919 % buckets  # a fixed hash of the id: odd, so no two of 2,000 ids collide
    rng, step = np.random.default_rng(seed), 0
    for _ in range(epochs):
        for b in np.array_split(rng.permutation(len(K.Y)), len(K.Y) // batch):
            step += 1
            for j in np.unique(h[K.Y[b].numpy()]):
                B[j] = (1 - alpha) * B[j] + alpha * (step - A[j])
                A[j] = step
    return 1 / B[h]  # the chance that an item is in a batch


p = stream_estimate()
exact = 1 - (1 - K.count / K.count.sum()) ** 512  # the chance that a batch of 512 holds the item
ok = K.count > 0
print(f"correlation of log estimate with log exact: {np.corrcoef(np.log(p[ok]), np.log(exact[ok]))[0, 1]:.3f}")
LOGP = torch.tensor(np.log(p), dtype=torch.float32)


def streamed(model, hist, y):
    logits = model.users(hist) @ model.items(y).T / K.TAU - LOGP[y][None, :]
    return F.cross_entropy(logits, torch.arange(len(y)))


for name, loss in (("exact counts", K.in_batch_logq), ("streamed estimate", streamed)):
    recall, head, tail, utility, _ = K.judge(K.fit(loss))
    print(f"{name:18s} recall at 50 {recall:.4f}, decile 1 {head:.3f}, deciles 2-10 {tail:.3f}")
