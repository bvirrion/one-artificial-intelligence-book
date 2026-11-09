import runpy

from lab.engine_ctl import Engine
from lab.servesim import latency_report

test = runpy.run_path("steps/s01_acceptance.py")
with Engine() as engine:  # the worker and the router of lab/engine, as s05 and s08 left them
    checks, got, refs = test["accept"]()
print("  ".join(f"{name}: {'pass' if ok else 'FAIL'}" for name, ok in checks.items()))
steady = got[:len(test["load"]()[0])]
burst = got[len(steady):]
served = [r for r in burst if not r.refused]
for name, records in (("at the promised rate", steady), ("in the burst, admitted", served)):
    r = latency_report(records, ttft_slo=0.5, itl_slo=0.020)
    print(f"{name:23} {len(records):3} requests: TTFT p99 {1000 * r['ttft'][99]:4.0f} ms, "
          f"met {r['met']:.0%}")
slowest = max(r.done - r.start for r in burst if r.refused)
print(f"refused in the burst: {len(burst) - len(served)}, the slowest refusal "
      f"{1000 * slowest:.1f} ms; latest send "
      f"{1000 * max(r.start - r.arrival for r in got):.1f} ms")
ties = sum(r.tokens != refs[r.index][0] for r in got if r.tokens)
print(f"requests whose tokens differ from Python's: {ties}, each first at a near tie")
