"""Exercise 3: the series a label set makes. Each label's number of values; the series are their product."""
from math import prod

designs = {
    "step time by rank": {"rank": 4096},
    "step time by rank and node": {"rank": 4096, "node": 512},
    "step time by node": {"node": 512},
    "loss by rank and step": {"rank": 4096, "step": 1_000_000},
    "all-reduce time by bucket and rank": {"bucket": 40, "rank": 4096},
}
for name, labels in designs.items():
    print(f"{name:36} {prod(labels.values()):16,} series as labels, if every combination occurs")
print("a rank lives on exactly one node: rank and node together make 4,096 series that occur, not 2,097,152")
