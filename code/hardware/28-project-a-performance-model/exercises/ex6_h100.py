"""Exercise 28.6: the share of the H100's peak the Llama points need, fitted on those three
points alone (a diagnosis, not a validation), with the plain schedule and with v = 4."""
import common  # noqa: F401
from acceptance import fit
from points import test
from throughput import error

llama = [x for x in test if x.paper == "F3"]
for v in (1, 4):
    f, o = fit(llama, v=v)
    print(f"v = {v}: f = {f:.2f}; " + ", ".join(f"{error(x, f, o, v=v):+.1%}" for x in llama))
