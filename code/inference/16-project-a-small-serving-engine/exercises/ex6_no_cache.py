"""The worker without its prefix cache, against the worker as it is, on s10's trace."""
import tempfile

from _edit import edited
from lab.engine_ctl import ENGINE, Engine
from lab.servesim import latency_report
from lab.trace import chat_trace

trace = chat_trace(40.0, 4.0, seed=3)
off = ("worker.cpp", "while (hit < int(s->hashes.size()) && cached.count(s->hashes[hit])) hit++;", "")
print("worker            TTFT p50  TTFT p99  met   compute (s)  blocks from the cache")
with tempfile.TemporaryDirectory() as tmp:
    for name, source in (("with its cache", ENGINE), ("without", edited(tmp, [off]))):
        with Engine(source=source) as engine:
            records = [r for r in engine.replay(trace) if not r.refused]
            stats = engine.stats()
        r = latency_report(records, ttft_slo=0.5, itl_slo=0.020)
        print(f"{name:16}  {1000 * r['ttft'][50]:5.0f} ms  {1000 * r['ttft'][99]:5.0f} ms  {r['met']:4.0%}  "
              f"{stats['seconds']:10.1f}  {stats['hits']:6.0f}")
