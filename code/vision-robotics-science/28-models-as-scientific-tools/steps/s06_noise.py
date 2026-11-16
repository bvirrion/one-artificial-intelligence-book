"""Noise. The loop runs 60 hours and reports its best measurement. As the noise grows, how
far is the reported value above the truth, and is the candidate a hit? Then a replicate
rule: 9 of the 60 hours re-measure the top three, and the report is the mean."""
import numpy as np
import simlab

lab = simlab.Lab()
print("noise   reported  true   a hit  |  with replicates: reported  true   a hit")
for noise in (0.05, 0.3, 0.6, 1.0):
    lab.noise = noise
    plain, checked = [], []
    for seed in range(50):
        rng = np.random.default_rng(seed)
        order, seen = simlab.closed_loop(lab, 60, rng)
        best = order[np.argmax(seen)]
        plain.append((seen.max(), lab.truth[best], lab.hits[best]))
        order, seen = simlab.closed_loop(lab, 51, np.random.default_rng(seed))
        best, value = simlab.replicate(lab, order, seen, rng)
        checked.append((value, lab.truth[best], lab.hits[best]))
    (a, b, c), (d, e, f) = np.mean(plain, 0), np.mean(checked, 0)
    print(f"{noise:5.2f}   {a:8.2f}  {b:4.2f}  {c:5.0%}  |  {d:25.2f}  {e:4.2f}  {f:5.0%}")
