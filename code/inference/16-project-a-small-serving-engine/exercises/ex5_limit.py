"""The admission limit, requests that may wait beyond the 8 slots, at 0, 2, 8 and 32, on the acceptance test's load."""
import runpy
from pathlib import Path

from lab.engine_ctl import Engine
from lab.servesim import latency_report

test = runpy.run_path(str(Path(__file__).resolve().parents[1] / "steps" / "s01_acceptance.py"))
steady, burst = test["load"]()
print("limit  steady met  burst: refused  admitted met  TTFT p99")
for limit in (0, 2, 8, 32):
    with Engine(limit=limit) as engine:
        got = engine.replay(steady + burst, timeout=120)
    first, then = got[:len(steady)], got[len(steady):]
    served = [r for r in then if not r.refused]
    a = latency_report([r for r in first if not r.refused], ttft_slo=0.5, itl_slo=0.020)
    b = latency_report(served, ttft_slo=0.5, itl_slo=0.020)
    print(f"{limit:5}  {a['met']:10.0%}  {len(then) - len(served):7}/{len(then)}  {b['met']:12.0%}  "
          f"{1000 * b['ttft'][99]:6.0f} ms")
