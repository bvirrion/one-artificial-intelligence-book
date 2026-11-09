"""Problem: the cost of being polite. Chapter 9's chat trace, users who leave early, an assumed price of compute, and
a client that leaves on purpose. Parts I-III print what the solution uses."""
import random
import runpy
from pathlib import Path

fig = runpy.run_path(str(Path(__file__).parents[1] / "figures" / "fig_streaming.py"))
trace = fig["chat_trace"](600.0, 4.0, seed=19)
COST, LAG, MONTH = 2.0, 5, 30 * 86400 / 600  # $ per million output tokens computed; months per run
total = sum(r.output for r in trace)
print(f"Part I: {len(trace)} requests, {total:,} output tokens in 10 minutes")
for share in (0.1, 0.2, 0.3):
    none, cancel = fig["waste"](share)
    print(f"  {share:.0%} leave: computed for nobody {100 * none:5.2f} % without cancellation, "
          f"{100 * cancel:4.2f} % with; a month: ${none * total * MONTH * COST / 1e6:,.0f} "
          f"against ${cancel * total * MONTH * COST / 1e6:,.0f}")
rng = random.Random(19)
delivered = computed = 0
for r in trace:  # Part II: 20 % leave; what each policy would bill
    read = rng.randrange(r.output) if rng.random() < 0.2 else r.output
    delivered += read
    computed += min(r.output, read + LAG) if read < r.output else read
print(f"Part II: billing the tokens delivered {delivered:,}, the tokens computed {computed:,} "
      f"({100 * (computed / delivered - 1):.2f} % more)")
for rate, cap in ((100, None), (100, 10)):
    sent = rate if cap is None else min(rate, cap)
    print(f"Part III: a client opening {rate} streams a second of max 2,048 tokens, leaving at the "
          f"first token{'' if cap is None else f', limited to {cap} a second'}: "
          f"{sent * 2048:,} tokens/s without cancellation, {sent * (1 + LAG):,} with")
