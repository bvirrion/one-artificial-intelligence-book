"""Exercise 4: persistent chains with other buffer sizes, resets and chain lengths, against CD-10."""
import _path  # noqa: F401
from s06_cd import evaluate, train
from s08_pcd import persistent

for size, reset, k in ((1000, 0.05, 10), (256, 0.05, 10), (10000, 0.05, 50), (10000, 0.0, 10)):
    ll, truth, modes, quality = evaluate(train(persistent(size=size, reset=reset, k=k)))
    print(f"buffer {size:5d}, reset {reset:.2f}, k {k:2d}: test log-likelihood {ll:.3f};"
          f" long chains: modes {modes}, near a cluster {quality:.3f}")
