"""Exercise 8: which requested classes the conditional model draws, 50 samples per class."""
import _path  # noqa: F401
import torch
from s01_sequence import digits
from s06_centre import sample
from s09_gated import GatedPixelCNN
from s11_class import train_conditional
from sklearn.linear_model import LogisticRegression

tr, tr_y, te, te_y = digits()
model = train_conditional(GatedPixelCNN(classes=10), tr, tr_y)
judge = LogisticRegression(max_iter=2000).fit(tr.flatten(1).numpy(), tr_y.numpy())
wanted = torch.arange(10).repeat_interleave(50)
s = sample(model, 500, torch.Generator().manual_seed(0), y=wanted)
got = torch.from_numpy(judge.predict(s.flatten(1).numpy()))
real = torch.from_numpy(judge.predict(te.flatten(1).numpy()))
print("class  samples judged right  most common other answer  test digits judged right")
for k in range(10):
    mine = got[wanted == k]
    other = mine[mine != k]
    top = int(other.mode().values) if len(other) else None
    common = f"{top} ({int((other == top).sum())})" if len(other) else "-"
    ok = (real[te_y == k] == k).float().mean()
    print(f"{k:5d}  {(mine == k).float().mean():20.2f}  {common:>24}  {ok:24.2f}")
print(f"all: {(got == wanted).float().mean():.3f}")
