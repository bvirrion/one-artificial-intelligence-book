import numpy as np
from lab.base_model import base_model
from lab.pyengine import PyEngine
from lab.servesim import Continuous
from lab.trace import poisson_trace

model, tok = base_model()
SECONDS = 20.0
chats = poisson_trace(8.0, SECONDS, prompt=(8, 16), output=(64, 96), seed=1, block=128)
documents = poisson_trace(16.0, SECONDS, prompt=112, output=(4, 8), seed=2, block=128,
                          tenant=1)
BOTH = sorted(chats + documents, key=lambda r: r.t)


def gaps_ms(records, tenant):
    """Every gap between two tokens of one tenant's requests, in milliseconds."""
    return 1000 * np.concatenate([np.diff(r.times) for r in records if r.tenant == tenant])


def ttft_p90(records, tenant):
    ttft = [r.first - r.arrival for r in records if r.tenant == tenant]
    return 1000 * np.percentile(ttft, 90)


print("trace                 chat ITL p50    p99    max   chat TTFT p90   documents' (ms)")
for name, trace in [("chats alone", chats), ("chats and documents", BOTH)]:
    records = PyEngine(model, 8, Continuous()).run(trace, timeout=4 * SECONDS)
    itl = gaps_ms(records, 0)
    docs = f"{ttft_p90(records, 1):17.1f}" if trace is BOTH else f"{'-':>17}"
    print(f"{name:21} {np.percentile(itl, 50):12.2f} {np.percentile(itl, 99):6.2f}"
          f" {itl.max():6.1f} {ttft_p90(records, 0):15.1f}{docs}")
