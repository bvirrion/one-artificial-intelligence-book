"""Weekend problem: the bill for a petabyte, from s11's price table (Azure Blob Hot LRS, East US, read 2026-11-06)."""
import ast
from pathlib import Path

# Internet egress, Microsoft network routing, East US, same date: (GB from which the price applies, $ per GB).
EGRESS = [(0, 0.0), (100, 0.087), (10_335, 0.083), (51_295, 0.07), (153_695, 0.05)]


def s11():
    """s11's price table and functions, without its printing loop."""
    tree = ast.parse((Path(__file__).parents[1] / "steps" / "s11_bill.py").read_text(encoding="utf8"))
    tree.body = [n for n in tree.body if not isinstance(n, ast.Expr | ast.For)]
    space = {}
    exec(compile(tree, "s11_bill.py", "exec"), space)
    return space


def egress_cost(gb):
    cost = 0.0
    for (start, price), (end, _) in zip(EGRESS, [*EGRESS[1:], (float("inf"), 0)], strict=True):
        cost += max(0.0, min(gb, end) - start) * price
    return cost


space = s11()
PIB = 2**50
gb = PIB / space["GB"]
store = space["storage_cost"](gb)
print(f"1 PiB = {gb:,.0f} GB: storage {store:,.0f} $ a month, {store / gb:.6f} $ per GB on average")
print("object size   objects            writes $ once   reads $ a month at 10 epochs")
for size in (4096, 2**20, 2**28):
    b = space["bill"](PIB, size, 10)
    print(f"{size:11,d}   {b['objects']:16,d}   {b['writes']:14,.0f}   {b['reads']:30,.0f}")
per_byte = store / PIB
for reads in (1, 10, 100):
    crossover = reads * space["READ"] / per_byte
    print(f"reads per object per month {reads:3d}: requests cost more than storage below {crossover:,.0f} bytes")
print(f"copying the petabyte out once over the internet: {egress_cost(gb):,.0f} $")
