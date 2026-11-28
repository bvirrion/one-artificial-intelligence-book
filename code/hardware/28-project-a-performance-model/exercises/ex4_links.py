"""Exercise 28.4: the stated inputs moved: NVLink at the quoted total (both directions) instead
of one direction, and the latencies ten times larger. The fitted f and the test errors of
Narayanan's held-out rows. Published and stated inputs; a model."""
import common  # noqa: F401
import throughput
from acceptance import fit
from points import dev, test
from throughput import error

rows = [x for x in test if x.paper == "F1"]
for label, change in (("as stated", {}), ("NVLink doubled", {"NVLINK": {"A100": 600e9, "H100": 900e9}}),
                      ("latencies x10", {"ALPHA_NVLINK": 50e-6, "ALPHA_NET": 100e-6})):
    saved = {k: getattr(throughput, k) for k in change}
    for k, v in change.items():
        setattr(throughput, k, v)
    f, o = fit(dev)
    print(f"{label:15} f = {f:.2f}: " + ", ".join(f"{x.name} {error(x, f, o):+.1%}" for x in rows))
    for k, v in saved.items():
        setattr(throughput, k, v)
