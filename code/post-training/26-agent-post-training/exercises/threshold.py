"""Exercise 6: the call threshold from s09's runs. p is the small sums' direct accuracy before RL; q their accuracy when
every one gets a call, read from the run at price 0, which calls on all of them; a call pays below the price q - p.

    python exercises/threshold.py
"""
import math

from lab.sft import cached

runs = {c: cached("lab.tool_env:rl_trial", cost=c) for c in (0.0, 0.2, 0.4, 0.6, 0.8)}
zero = runs[0.0]
p, q = zero["direct_before"]["small"], zero["after"]["small"]["right"]
n = zero["after"]["small"]["n"]
se = math.sqrt(p * (1 - p) / n)
called = zero["after"]["small"]["called"]
print(f"small sums: p = {p:.2f} (standard error {se:.2f}), q = {q:.2f} with a call on {called:.2f} of them;"
      f" a call pays below the price {q - p:.2f}")
ps, qs = zero["direct_before"]["sum"], zero["after"]["sum"]["right"]
print(f"three-digit sums: p = {ps:.2f}, q = {qs:.2f}; a call pays below the price {qs - ps:.2f}")
print("price  pays?  greedy call rate after   direct after   threshold with it")
for c, r in runs.items():
    pa = r["direct_after"]["small"]
    print(f"{c:<7.1f}{'yes' if c < q - p else 'no':<7}{r['after']['small']['called']:>22.2f}{pa:>15.2f}"
          f"{q - pa:>20.2f}")
