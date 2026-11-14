import torch
import torch.nn.functional as F
from copier import copy_losses, repeats
from lab.base_model import base_model
from lab.corpus import load_corpus

model, tok = base_model("base")
model.eval()
corpus = load_corpus("base")
x, y, spans = repeats(corpus.val, 256, torch.Generator().manual_seed(5))  # held-out text
a, b, n = spans[0]
print(f"a window of {x.shape[1]} tokens; {n} of them, from position {a}, again at {b}:")
print(repr(tok.decode(x[0, b : b + n].tolist())))
first, second = copy_losses(model, x, y, spans)
print(f"BASE, held-out text: first copy {first:.2f} nats, second copy {second:.2f}")
r = torch.randint(0, 512, (64, 32), generator=torch.Generator().manual_seed(7))
ids = torch.cat([r, r], 1)  # 32 random tokens, then the same 32 again
with torch.no_grad():
    loss = F.cross_entropy(model(ids)[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
print(f"BASE, random tokens:  first copy {loss[:, :31].mean():.2f} nats, "
      f"second copy {loss[:, 32:].mean():.2f}")
