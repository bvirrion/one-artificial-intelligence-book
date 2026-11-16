"""Batches: the lab runs 8 experiments at once, so each round picks 8. Greedy takes the 8
best by expected improvement; diverse skips any candidate within 1 of one already picked
(descriptors scaled to unit spread). Then greedy on the library as drawn, repeats and all."""
import numpy as np
import simlab

print("library   batch    round 1: repeats  close pairs   different hits in 5 rounds")
for library, diverse in (("distinct", False), ("distinct", True), ("as drawn", False)):
    lab = simlab.Lab(distinct=library == "distinct")
    repeats, close, found = [], [], []
    for seed in range(100):
        order, _ = simlab.closed_loop(lab, 50, np.random.default_rng(seed), batch=8,
                                      diverse=diverse)
        first = order[10:18]
        repeats.append(8 - len({lab.keys[i] for i in first}))
        x = lab.x[first]
        close.append((np.linalg.norm(x[:, None] - x[None], axis=-1) < 1.0).sum() // 2 - 4)
        found.append(len({lab.keys[i] for i in order if lab.hits[i]}))
    total = len({key for key, hit in zip(lab.keys, lab.hits, strict=True) if hit})
    name = "diverse" if diverse else "greedy"
    print(f"{library:8s}  {name:7s}  {np.mean(repeats):16.2f}  {np.mean(close):11.1f}   "
          f"{np.mean(found):.2f} of {total}")
