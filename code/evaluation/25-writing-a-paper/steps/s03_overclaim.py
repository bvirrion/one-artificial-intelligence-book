from claimmap import MAP, Claim
from evidence import flat

values = flat()
rises = {f"{a}-{b}": values[f"family/exact/curve/{b}"] - values[f"family/exact/curve/{a}"]
         for a, b in ((16, 24), (24, 32), (32, 48), (48, 64))}
DRAFT_ONE = [
    Claim("exact match jumps between widths 32 and 48",
          ("family/exact/curve/32", "family/exact/curve/48"), "table 1",
          lambda v: max(rises, key=rises.get) == "32-48"),
    Claim("edit distance improves smoothly",
          ("family/edit share less line 90/0", "family/edit share less line 90/1"),
          "abstract", lambda v: -v["settings/margin"] < v["family/edit share less line 90/0"]
          and v["family/edit share less line 90/1"] < v["settings/margin"]),
    Claim("the effect holds across seeds and model scales", (), "abstract"),
    MAP["more sums"],
]
for claim in DRAFT_ONE:
    if not claim.evidence:
        said = "UNSUPPORTED (no evidence in the map)"
    else:
        said = "supported" if claim.test(values) else "UNSUPPORTED (its evidence says no)"
    print(f"{said:<37}{claim.text}")
