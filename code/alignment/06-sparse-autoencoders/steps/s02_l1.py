from lab.sae import sae_report, train_sae
from truth import recovery, shrinkage, toy_hidden

h, x, W = toy_hidden()
print("penalty    L0    FVU  recovered  shrinkage")
for l1 in (0.01, 0.03, 0.1, 0.3, 1.0):
    sae = train_sae(h, m=40, l1=l1, batch_size=1024)
    r = sae_report(sae, h)
    cos = recovery(sae, W)
    found = (cos > 0.9).sum().item()
    print(f"{l1:7.2f}  {r['l0']:5.2f}  {r['fvu']:5.3f}  {found:5d}/{len(cos)}"
          f"  {shrinkage(sae, h, x, W):9.2f}")
