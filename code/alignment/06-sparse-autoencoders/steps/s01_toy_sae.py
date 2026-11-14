from lab.sae import sae_report, train_sae
from truth import recovery, toy_hidden

h, x, W = toy_hidden()  # 5 numbers per sample, sums of 17 stored feature directions
print(f"{h.shape[0]} hidden vectors of {h.shape[1]} numbers; true features on per sample: "
      f"{(x > 0).sum(1).float().mean():.2f}")
sae = train_sae(h, m=40, l1=0.1, batch_size=1024)  # 40 directions, an L1 penalty
r = sae_report(sae, h)
cos = recovery(sae, W)
print(f"L1 SAE: L0 {r['l0']:.2f}, fraction of variance unexplained {r['fvu']:.3f}")
print(f"true features with a dictionary row at cosine > 0.9: {(cos > 0.9).sum().item()} "
      f"of {len(cos)}")
print("best cosine of each:", " ".join(f"{c:.2f}" for c in cos))
