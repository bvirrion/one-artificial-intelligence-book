"""Exercise 24.6: the chat mix of step 9 again, with the share of prompt blocks a prefix cache
could serve (lab.trace's describe) billed at the cached-input price, for every model in the
table. The cache's write charge is left out."""
import csv

from common import STEPS
from lab.trace import chat_trace, describe

trace = chat_trace(600, 2.0, block=8192)
i, o = sum(r.prompt for r in trace), sum(r.output for r in trace)
hit = describe(trace)["block_hit"]
print(f"chat: {hit:.1%} of prompt blocks could be cached")
for row in csv.DictReader((STEPS.parents[3] / "data/inference/api_prices_2026-11.csv").open()):
    pin, pc, pout = (float(row[k]) for k in ("input", "cached_input", "output"))
    plain = (i * pin + o * pout) / (i + o)
    cached = (i * (1 - hit) * pin + i * hit * pc + o * pout) / (i + o)
    print(f"{row['model']:17}: blended ${plain:6.3f}, with cached reads ${cached:6.3f}, "
          f"{1 - cached / plain:4.0%} less")
