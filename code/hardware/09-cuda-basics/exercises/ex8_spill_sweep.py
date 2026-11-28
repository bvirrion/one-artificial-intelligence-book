"""s18's kernel compiled with -maxrregcount from 24 to 72: the registers ptxas used, the bytes
it spilled, and the occupancy each register count allows at 256 threads a block."""
from pathlib import Path

from lab.gpusim import CC80, occupancy
from nvcc import NVCC, resources

source = Path(__file__).resolve().parents[1] / "steps" / "s18_spill.cu"
if NVCC is None:
    raise SystemExit("no nvcc on this machine")
for cap in (24, 32, 40, 48, 56, 64, 72):
    (r,) = resources(source, f"-maxrregcount={cap}").values()
    o = occupancy(CC80, 256, r["registers"], 0)
    print(f"cap {cap:2d}: {r['registers']:2d} registers, {r['spill_stores']:3d} bytes spilled,"
          f" occupancy {o['occupancy']:6.1%}")
