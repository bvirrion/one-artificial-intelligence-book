"""The prefill budget, rows in one step, at 32, 256 (the worker's) and 2,048, on s10's trace."""
import tempfile

from _edit import edited
from lab.engine_ctl import Engine
from lab.servesim import latency_report
from lab.trace import chat_trace

trace = chat_trace(40.0, 4.0, seed=3)
print("budget  TTFT p50  TTFT p99  ITL p99  met   compute (s)")
with tempfile.TemporaryDirectory() as tmp:
    for budget in (32, 256, 2048):
        line = ("worker.cpp", "constexpr int BUDGET = 256;", f"constexpr int BUDGET = {budget};")
        with Engine(source=edited(f"{tmp}/{budget}", [line])) as engine:
            records = [r for r in engine.replay(trace) if not r.refused]
            seconds = engine.stats()["seconds"]
        r = latency_report(records, ttft_slo=0.5, itl_slo=0.020)
        print(f"{budget:6}  {1000 * r['ttft'][50]:5.0f} ms  {1000 * r['ttft'][99]:5.0f} ms  "
              f"{1000 * r['itl'][99]:4.1f} ms  {r['met']:4.0%}  {seconds:6.1f}")
