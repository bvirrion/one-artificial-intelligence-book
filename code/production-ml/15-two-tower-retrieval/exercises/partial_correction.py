"""In-batch negatives with the logit lowered by beta log q, for five values of beta."""
import torch
import torch.nn.functional as F
import ttkit as K


def partial(beta):
    def loss(model, hist, y):
        logits = model.users(hist) @ model.items(y).T / K.TAU - beta * K.LOGQ[y][None, :]
        return F.cross_entropy(logits, torch.arange(len(y)))
    return loss


print("beta   recall at 50   decile 1   deciles 2-10   utility   coverage")
for beta in (0.0, 0.25, 0.5, 0.75, 1.0):
    recall, head, tail, utility, cover = K.judge(K.fit(partial(beta)))
    print(f"{beta:4.2f} {recall:14.4f} {head:10.3f} {tail:14.3f} {utility:9.4f} {cover:10.3f}")
