"""Exercise 7: finding contamination from the model. The model of s13 trained again, and its loss on the answer of
each benchmark item, by how the item leaked; then the loss as a test of which items leaked."""
import torch
import torch.nn.functional as F
from _step import run

ns = run("s13_inflate.py", stop="def right(")
model, tok, test, leaked, GROUPS = ns["model"], ns["tok"], ns["test"], ns["leaked"], ns["GROUPS"]


@torch.no_grad()
def answer_loss(q, a):
    """Mean loss, in nats per token, of the answer's tokens after the question."""
    prompt, answer = tok.encode(f"\n\nQ: {q} A:"), tok.encode(f" {a}\n\n")
    ids = torch.tensor([prompt + answer])
    model.eval()
    logits = model(ids[:, :-1])
    return F.cross_entropy(logits[0, len(prompt) - 1:], ids[0, len(prompt):]).item()


loss = [answer_loss(q, a) for q, a in test]
print(f"{'items':>24}{'n':>5}{'mean answer loss':>18}")
for g, (how, copies) in enumerate(GROUPS):
    mine = [i for i, (gg, _) in leaked.items() if gg == g]
    print(f"{how + f', {copies:,} copies':>24}{len(mine):5d}{sum(loss[i] for i in mine) / len(mine):18.3f}")
clean = [i for i in range(300) if i not in leaked]
print(f"{'never leaked':>24}{len(clean):5d}{sum(loss[i] for i in clean) / len(clean):18.3f}")
for g, (how, copies) in enumerate(GROUPS):
    mine = [i for i, (gg, _) in leaked.items() if gg == g]
    auc = sum((loss[i] < loss[j]) + 0.5 * (loss[i] == loss[j]) for i in mine for j in clean) / (len(mine) * len(clean))
    print(f"chance that a {how} item ({copies:,} copies) has a lower loss than a never-leaked one: {auc:.3f}")
