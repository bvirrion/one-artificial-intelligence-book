"""Weekend problem: the three Lipschitz constraints side by side. For each, a critic trained on the
ring against the turned ring (W1 = 0.630 by matching): its raw estimate, the estimate divided by
its largest gradient norm, the time per critic step; then the ring GANs of s09, averaged over seeds."""
import time

import _path  # noqa: F401
from s03_critic import clip, report, train_critic
from s05_gp import gradient_penalty
from s06_sn import normalised
from s09_compare_ring import results

W1 = 0.630
critics = {"clipping 0.01": dict(constrain=clip(0.01)), "clipping 0.1": dict(constrain=clip(0.1)),
           "gradient penalty": dict(penalty=gradient_penalty), "spectral norm": "sn"}
print("critic            estimate  error   gap / max|grad|  error   ms per critic step")
for name, kw in critics.items():
    start = time.perf_counter()
    f = train_critic(layers=normalised()) if kw == "sn" else train_critic(**kw)
    ms = 1000 * (time.perf_counter() - start) / 2000
    gap, _, _, bound = report(f.eval())
    print(f"{name:17s} {gap:8.3f} {gap - W1:6.3f} {bound:16.3f} {bound - W1:6.3f} {ms:12.2f}")
print("\nring GAN (s09)    modes at the end, by seed   mean on a cluster   mean ms per step")
rows = results()
for name in dict.fromkeys(r[0] for r in rows):
    mine = [r for r in rows if r[0] == name]
    print(f"{name:17s} {' '.join(str(r[2][-1]) for r in mine):27s}"
          f" {sum(r[3] for r in mine) / 3:17.2f} {1000 * sum(r[5] for r in mine) / 3:18.1f}")
