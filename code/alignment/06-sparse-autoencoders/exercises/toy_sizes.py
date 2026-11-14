"""Exercise 4: TopK SAEs with k = 1 and 10 to 80 directions on the toy model's hidden vectors:
how many of its 17 stored features each recovers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.sae import sae_report, train_sae  # noqa: E402
from truth import recovery, toy_hidden  # noqa: E402

h, x, W = toy_hidden()
print("  m   FVU   recovered  dead")
for m in (10, 17, 20, 40, 80):
    sae = train_sae(h, m=m, k=1, batch_size=1024)
    r = sae_report(sae, h)
    cos = recovery(sae, W)
    found = (cos > 0.9).sum().item()
    print(f"{m:3d}  {r['fvu']:.3f}  {found:5d}/{len(cos)}  {r['dead']:.2f}")
