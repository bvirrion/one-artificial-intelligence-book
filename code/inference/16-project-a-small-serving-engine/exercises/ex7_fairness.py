"""An eighth mutant: the router serves its queue first come, first served, instead of by the virtual token
counter. A heavy tenant sends eight times the light one's rate; the router lets 8 wait beyond the slots."""
import tempfile
from dataclasses import replace

from _edit import edited
from lab.engine_ctl import ENGINE, Engine
from lab.servesim import latency_report
from lab.trace import chat_trace

heavy = chat_trace(30.0, 16.0, seed=6)
light = [replace(r, tenant=1, session=None) for r in chat_trace(30.0, 2.0, seed=7)]
trace = sorted(heavy + light, key=lambda r: r.t)
fifo = ("router.rs", "let k = (0..st.queue.len()).min_by(", "let k = (0..1).min_by(")
print("router   tenant  requests  refused  TTFT p50  TTFT p99  met")
with tempfile.TemporaryDirectory() as tmp:
    for name, source in (("counter", ENGINE), ("fifo", edited(tmp, [fifo]))):
        with Engine(source=source, limit=8) as engine:
            got = engine.replay(trace, timeout=120)
        for tenant in (0, 1):
            mine = [r for r in got if r.tenant == tenant]
            served = [r for r in mine if not r.refused]
            r = latency_report(served, ttft_slo=0.5, itl_slo=0.020)
            print(f"{name:7}  {tenant:6}  {len(mine):8}  {len(mine) - len(served):7}  {1000 * r['ttft'][50]:5.0f} ms"
                  f"  {1000 * r['ttft'][99]:5.0f} ms  {r['met']:4.0%}")
