import hashlib

import torch
from lab.base_model import base_model, base_report
from lab.kv import SPECIALS

model, tok = base_model()
PROMPT = torch.tensor([tok.encode("The cell is the smallest")])  # 8 tokens
NEW = 120  # with the prompt, the model's whole block of 128
MARGIN = 0.01  # a method that changes the weights may cost at most this much validation loss


@torch.no_grad()
def greedy(model, ids, n):
    """The reference: the whole text through the model at every step, no cache, chat ids never chosen."""
    for _ in range(n):
        logits = model(ids)[0, -1]
        logits[list(SPECIALS)] = float("-inf")
        ids = torch.cat([ids, logits.argmax().view(1, 1)], dim=1)
    return ids[0, PROMPT.shape[1]:].tolist()


def accept(name, tokens, val, reference, base_val):
    """A row passes if it writes the reference's tokens, or, when it changes the weights, stays within MARGIN."""
    same = sum(a == b for a, b in zip(tokens, reference, strict=True))
    ok = same == len(reference) or val - base_val <= MARGIN
    return f"{name:28} same tokens {same:3}/{len(reference)}  val {val:.4f}  {'pass' if ok else 'FAIL'}"


reference = greedy(model, PROMPT, NEW)
print("prompt ids:", PROMPT[0].tolist())
print("reference digest:", hashlib.sha256(str(reference).encode()).hexdigest()[:12])
print("text:", repr(tok.decode(reference)[:72]))
print(accept("the reference itself", reference, base_report()["val"], reference, base_report()["val"]))
