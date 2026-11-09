import time
from dataclasses import replace

import numpy as np
import torch
from lab.base_model import BASE
from lab.engine_ctl import Engine
from lab.export import latency_model
from lab.pyengine import PyEngine
from lab.servesim import Continuous, latency_report
from lab.trace import Request, chat_trace, prompt_tokens

TRACE = chat_trace(30.0, 3.0, seed=4)
MODEL = latency_model(replace(BASE, block_size=2048))
LONG = [Request(0.0, 512, 64, prefix=tuple(range(100 * k, 100 * k + 32))) for k in range(8)]


def show(name, records):
    served = [x for x in records if not getattr(x, "refused", None)]
    r = latency_report(served, ttft_slo=0.5, itl_slo=0.020)
    print(f"{name:24} {r['tokens_per_s']:5.0f} tokens/s  "
          f"TTFT p50/p99 {1000 * r['ttft'][50]:4.0f}/"
          f"{1000 * r['ttft'][99]:5.0f} ms  ITL p50 {1000 * r['itl'][50]:4.1f} ms  "
          f"met {r['met']:.0%}")


show("Python, PyEngine", PyEngine(MODEL, 8, Continuous()).run(TRACE))  # 8 slots, as ours
with Engine() as engine:
    show("C++ worker, Rust router", engine.replay(TRACE))
    alone = engine.replay(LONG[:1])[0]
    eight = engine.replay(LONG)
# Why: the same two pieces of work alone, a prefill of 512 tokens and a step of 8 rows at 512.
with torch.no_grad():
    py = PyEngine(MODEL, 8, Continuous())
    start = time.perf_counter()
    py.prefill(0, prompt_tokens(LONG[0]))
    py_prefill = time.perf_counter() - start
    for s in range(1, 8):
        py.prefill(s, prompt_tokens(LONG[s]))
    start = time.perf_counter()
    for _ in range(20):
        py.decode(list(range(8)), [1] * 8)
    py_step = (time.perf_counter() - start) / 20
cpp_step = np.median(np.concatenate([np.diff(r.times[-32:]) for r in eight]))  # all prefilled
print(f"a prefill of 512 tokens: Python {1000 * py_prefill:.1f} ms, "
      f"the worker {1000 * (alone.first - alone.start):.1f} ms")
print(f"a step of 8 rows at 512: Python {1000 * py_step:.2f} ms, "
      f"the worker {1000 * cpp_step:.2f} ms")
