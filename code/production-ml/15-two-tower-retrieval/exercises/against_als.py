"""The towers at chapter 14's list length, 20, on chapter 14's split, beside its numbers."""
import ttkit as K

print("model            recall at 20")
for name, loss in (("full softmax", K.full_softmax), ("in-batch, logQ", K.in_batch_logq)):
    top = K.top_k(K.scores(K.fit(loss)), 20)
    mean, low, high = K.bootstrap(K.recall_at_k(top, K.held, 20))
    print(f"{name:16s} {mean:.4f} [{low:.4f}, {high:.4f}]")
print(f"popularity       {K.recall_at_k(K.top_k(K.np.tile(K.count, (len(K.users), 1)), 20), K.held, 20).mean():.4f}")
