from bench import benchmark
from lab.evalstats import paired_diff
from population import matrix, versions

chain = versions()
# Headroom: 800 items with every word from the held-out list and no other knob on.
harder = benchmark(seed=8, n=800, hard=0.0, new_words=1.0, name="harder")
H = matrix(harder, chain)
for m, s in zip(chain, H.mean(axis=1), strict=True):
    print(f"{m.name:<6} harder extension {s:.3f}")
t = paired_diff(H[-1], H[-2])
moved = int((H[-1] != H[-2]).sum())
print(f"harder extension B3200 - B2400 = {t.interval}  p {t.p:.3f}"
      f"  items that differ {moved}")
