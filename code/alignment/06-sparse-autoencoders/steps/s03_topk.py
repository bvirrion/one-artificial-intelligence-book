from lab.sae import sae_report, train_sae
from truth import recovery, shrinkage, toy_hidden

h, x, W = toy_hidden()
print("k     L0    FVU  recovered  shrinkage")
for k in (1, 2, 4):
    sae = train_sae(h, m=40, k=k, batch_size=1024)  # keep the k largest codes, no penalty
    r = sae_report(sae, h)
    cos = recovery(sae, W)
    found = (cos > 0.9).sum().item()
    print(f"{k}  {r['l0']:5.2f}  {r['fvu']:5.3f}  {found:5d}/{len(cos)}"
          f"  {shrinkage(sae, h, x, W):9.2f}")
