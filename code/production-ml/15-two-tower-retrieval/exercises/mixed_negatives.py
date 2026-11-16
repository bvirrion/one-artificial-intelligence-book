"""Mixed negatives: the batch's positives plus M items drawn uniformly from the catalogue,
each logit lowered by the log of its probability under the mixture."""
import numpy as np
import torch
import torch.nn.functional as F
import ttkit as K

Q = K.count / K.count.sum()


def mixed(M):
    def loss(model, hist, y):
        extra = torch.randint(0, K.N, (M,))
        cand = torch.cat([y, extra])
        q = (len(y) * Q[cand.numpy()] + M / K.N) / (len(y) + M)  # the mixture's probability
        logits = model.users(hist) @ model.items(cand).T / K.TAU - torch.tensor(np.log(q), dtype=torch.float32)
        return F.cross_entropy(logits, torch.arange(len(y)))
    return loss


print("uniform extras   recall at 50   decile 1   deciles 2-10   utility")
for M in (0, 128, 512):
    recall, head, tail, utility, _ = K.judge(K.fit(mixed(M)))
    print(f"{M:14d} {recall:14.4f} {head:10.3f} {tail:14.3f} {utility:9.4f}")
