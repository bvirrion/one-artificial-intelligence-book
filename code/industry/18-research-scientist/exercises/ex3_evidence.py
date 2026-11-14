"""Exercise 3: evidence asked of research scientists against research engineers, as a ratio
of the two families' shares, and the firms the publication lines come from."""
from common import step

s = step("s01_rs.py")
for k in s["EVIDENCE"]:
    a, b = (s["total"](s["ev"], family=x, evidence=k) / s["total"](s["fam"], family=x)
            for x in s["FAMILIES"])
    print(f"{k:22} scientists {a:4.0%}  engineers {b:4.0%}  ratio {a / b if b else float('inf'):4.1f}")
for x in s["FAMILIES"]:
    by = {f: s["total"](s["ev"], firm=f, family=x, evidence="publications") for f in s["firms"]}
    print(f"publications, {x}:", ", ".join(f"{f} {v}" for f, v in by.items() if v))
