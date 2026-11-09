import torch
import torch.nn.functional as F
from lab.base_model import base_model, base_report
from lab.corpus import load_corpus

model, tok = base_model("base")
model.eval()
corpus, T = load_corpus(), model.cfg.block_size
g = torch.Generator().manual_seed(0)
starts = torch.randint(len(corpus.val) - T - 1, (256,), generator=g).tolist()
x = torch.stack([corpus.val[s : s + T] for s in starts])
y = torch.stack([corpus.val[s + 1 : s + T + 1] for s in starts])
with torch.no_grad():
    loss = F.cross_entropy(model(x).transpose(1, 2), y, reduction="none").mean(0)  # (T,)
print(f"the base model, T = {T}, validation loss {base_report('base')['val']:.4f}")
print("the loss at each position, averaged over 256 windows of validation prose")
for a, b in ((0, 1), (1, 8), (8, 32), (32, 64), (64, 96), (96, 128)):
    span = f"position {a}" if b == a + 1 else f"positions {a} to {b - 1}"
    print(f"  {span:20s} {loss[a:b].mean():.4f}")
