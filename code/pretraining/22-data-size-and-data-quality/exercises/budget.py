"""Weekend problem: the data-team budget. Prices are invented, per million tokens; exchange rates are this chapter's."""
import numpy as np
from lab.scaling import GridPoint, run_data

COMPUTE, CRAWL, FILTER, CURATED = 1.0, 0.02, 0.10, 3.0  # per million tokens seen, raw, filtered, curated
rows = {line[:20].strip(): line.split() for line in open("../outputs/s10_exchange.txt").read().splitlines()[2:]}
RAW, CLEANED = float(rows["spam 30%"][-2]), float(rows["spam 30%, filtered"][-1])  # worth per token seen
KEPT = 2_580_417 / 3_710_719  # share of the raw crawl the filter keeps (s06)
print(f"worth per token seen: raw crawl {RAW:.3f}, filtered {CLEANED:.3f}, curated 1.000; filter keeps {KEPT:.3f}")

target = 1.0  # a million clean tokens of training, plentiful data: nothing is repeated
seen = {"raw crawl": target / RAW, "filtered crawl": target / CLEANED, "curated": target}
raw = {"raw crawl": seen["raw crawl"], "filtered crawl": seen["filtered crawl"] / KEPT, "curated": 0.0}
cost = {k: COMPUTE * seen[k] + CRAWL * raw[k] for k in seen}
cost["filtered crawl"] += FILTER * raw["filtered crawl"]
cost["curated"] += CURATED * seen["curated"]
for k in seen:
    print(f"{k:15s} tokens seen {seen[k]:.3f}M  raw {raw[k]:.3f}M  cost {cost[k]:.3f}")
spare = cost["raw crawl"] - COMPUTE * seen["filtered crawl"] - CRAWL * raw["filtered crawl"]
print(f"the filter pays while it costs less than {spare / raw['filtered crawl']:.3f} per million raw tokens")
SALAD = float(rows["salad 30%, filtered"][-1])  # junk the filter cannot see: 93 % of it stays
data = {"salad crawl, filtered": (CRAWL + FILTER) * target / SALAD / (3_609_000 / 3_710_719), "curated": CURATED}
per_run = {"salad crawl, filtered": COMPUTE * target / SALAD, "curated": COMPUTE * target}
runs = (data["curated"] - data["salad crawl, filtered"]) / (per_run["salad crawl, filtered"] - per_run["curated"])
print(f"against a crawl of word salad, worth {SALAD:.3f} filtered, curated text bought once pays after "
      f"{runs:.1f} runs that each see it whole")

FRESH = np.array([2**16, 2**17, 2**18, 2**19, 2**20, 2**21, 2**22])
curve = np.array([run_data(GridPoint.tier("G3", int(D)), {})["held_out"] for D in FRESH])
for name, recipe in (("scarce clean", {"unique": 2**17}), ("scarce dirty", {"unique": 2**17, "junk": "spam",
                     "share": 0.3}), ("scarce filtered", {"unique": 2**17, "junk": "spam", "share": 0.3,
                                                          "filter": True})):
    held = np.mean([run_data(GridPoint.tier("G3", 2**20, seed=s), {**recipe, "data_seed": s - 1})["held_out"]
                    for s in (1, 2)])
    worth = float(np.exp(np.interp(held, curve[::-1], np.log(FRESH[::-1]))))
    print(f"{name:15s} held-out {held:.4f}, worth {worth:,.0f} clean tokens, {worth / 2**20:.3f} per token seen")
