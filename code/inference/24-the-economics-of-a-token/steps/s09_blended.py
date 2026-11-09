"""A blended price, dollars a million tokens of any kind, on two generated traffic mixes,
against the even average of the input and output prices. Prices: one model of the table."""
import csv
from pathlib import Path

from lab.trace import agent_trace, chat_trace

DATA = Path(__file__).resolve().parents[4] / "data" / "inference"
rows = csv.DictReader((DATA / "api_prices_2026-11.csv").open())
price = next(r for r in rows if r["model"] == "Claude Sonnet 5.5")
INPUT, OUTPUT = float(price["input"]), float(price["output"])


def blended(input_tokens, output_tokens):
    """What the traffic pays, spread over all its tokens."""
    paid = input_tokens * INPUT + output_tokens * OUTPUT
    return paid / (input_tokens + output_tokens)


even = (INPUT + OUTPUT) / 2
print(f"even average of ${INPUT:.2f} and ${OUTPUT:.2f}: ${even:.2f} a million")
mixes = {"chat": chat_trace(600, 2.0, block=8192), "agent": agent_trace(600, 20, block=65536)}
for name, trace in mixes.items():
    i, o = sum(r.prompt for r in trace), sum(r.output for r in trace)
    print(f"{name:5}: {len(trace):4} requests, input {i / (i + o):5.1%} of tokens "
          f"({i / o:4.1f}:1), blended ${blended(i, o):.2f} a million")
