"""Exercise 5: each firm's systems hiring by sub-family. How much of it is the physical build-out
of data centres and hardware?"""
from common import step

s = step("s01_systems.py")
for f in s["firms"]:
    tot = sum(s["n"][x, f] for x in s["subs"])
    dc = s["n"]["data centres and hardware", f]
    core = sum(s["n"][x, f] for x in ("kernels, compilers and performance", "inference and serving",
                                       "infrastructure and platforms"))
    print(f"{f:10} {tot:3} systems postings; data centres and hardware {dc:3} ({dc / tot:.0%});"
          f" kernels, inference and platforms {core:3} ({core / tot:.0%})")
