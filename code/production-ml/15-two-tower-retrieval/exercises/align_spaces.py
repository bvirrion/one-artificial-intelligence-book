"""Two towers trained from two seeds: can a rotation fitted on the item vectors map
today's queries into yesterday's index?"""
import numpy as np
import torch
import ttkit as K

old, new = K.fit(K.in_batch_logq), K.fit(K.in_batch_logq, seed=1)
with torch.no_grad():
    V_old, V_new = old.items(torch.arange(K.N)).numpy(), new.items(torch.arange(K.N)).numpy()
    q_new = new.users(K.test_hist).numpy()
u, _, vt = np.linalg.svd(V_new.T @ V_old)  # orthogonal Procrustes: the rotation W with V_new W near V_old
W = u @ vt
print(f"item vectors after the rotation: mean cosine with yesterday's {((V_new @ W) * V_old).sum(1).mean():.3f}")
for name, q, V in (("today's queries, today's items", q_new, V_new),
                   ("today's queries, yesterday's items", q_new, V_old),
                   ("rotated queries, yesterday's items", q_new @ W, V_old)):
    recall = K.recall_at_k(K.top_k(q @ V.T), K.held, 50).mean()
    print(f"{name:34s} recall at 50 {recall:.4f}")
