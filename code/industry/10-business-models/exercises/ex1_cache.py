"""Exercise 1: the blended price of DeepSeek-V3 and DeepSeek-R1 as the share of input tokens served
from the cache rises, with prices from their announcements."""
HIT = {"DeepSeek-V3": 0.07, "DeepSeek-R1": 0.14}   # input price on a cache hit, $ per million

from common import step  # noqa: E402

s = step("s01_prices.py")
for r in s["prices"]:
    if r["model"] in HIT:
        print(r["model"])
        for h in (0.0, 0.5, 0.9, 1.0):
            inp = (1 - h) * r["input"] + h * HIT[r["model"]]
            price = s["blended"]({"input": inp, "output": r["output"]})
            drop = 1 - price / s["blended"](r)
            print(f"  cache hits {h:4.0%}: input {inp:.3f}, blended {price:.4f}, {drop:5.1%} lower")
