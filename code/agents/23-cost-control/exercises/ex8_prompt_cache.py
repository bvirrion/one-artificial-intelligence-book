"""Exercise 8: every request carries the same 600-token system prompt. ASSISTANT's bill without
a prompt cache, and with one whose hits pay a tenth of the input price, at hit rates of 0.5,
0.9 and 0.99. The bill is computed from the token counts of s01; no model is run with it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from cascade import answers  # noqa: E402
from lab.llm import Usage, price  # noqa: E402
from models import PRICES  # noqa: E402
from traffic import traffic  # noqa: E402

SYSTEM = 600
tasks = traffic(3000, seed=1)
_, big = answers(tasks)
table = {**PRICES["base"], "cached_input": PRICES["base"]["input"] / 10}
for hit in (0.0, 0.5, 0.9, 0.99):
    bill = 0.0
    for t in tasks:
        u = big[t.prompt]["usage"]
        bill += price(Usage(u.input_tokens + SYSTEM, u.output_tokens, round(hit * SYSTEM)), table)
    print(f"prompt-cache hit rate {hit:4}: ${bill * 1e6 / len(tasks):8.2f} a million requests")
