import torch
from lab.base_model import base_model
from lab.kv import KVCache, forward_cached

model, tok = base_model()
DIGITS = torch.tensor([tok.token_text(t).isdigit() for t in range(tok.vocab_size)])  # True for 0 to 9 only


@torch.no_grad()
def greedy_masked(prompt, n, allowed):
    """Greedy decoding where every token outside `allowed` has its logit set to minus infinity."""
    ids, cache = torch.tensor([tok.encode(prompt)]), KVCache(model.cfg)
    logits, out = forward_cached(model, ids, cache)[0, -1], []
    for _ in range(n):
        out.append(int(logits.masked_fill(~allowed, float("-inf")).argmax()))
        logits = forward_cached(model, torch.tensor([[out[-1]]]), cache)[0, -1]
    return tok.decode(out)


print(f"{int(DIGITS.sum())} tokens allowed of {tok.vocab_size}")
for prompt in ("The boiling point of water, in degrees Celsius, is ", "The number of legs of a spider is ",
               "The year the first person walked on the Moon was ", "My favourite colour is "):
    print(f"{prompt!r:55} -> {greedy_masked(prompt, 4, DIGITS)}")
