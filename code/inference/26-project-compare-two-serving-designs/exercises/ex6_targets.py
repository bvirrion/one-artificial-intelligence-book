"""Exercise 6: the same simulated fleet judged by other targets: goodput of A and B, and the
difference, for four TTFT targets and two ITL targets."""
from common import step
from lab.servesim import fleet

F = step("s11_sim_scale")
Q, n = F["D"]["Q"], 16
trace = F["D"]["T"]["make"](F["PER_WORKER"] * n, F["SECONDS"])
runs = {k: fleet(trace, F["Design"](k), F["GPU"], n, F["SLOTS"], cache_blocks=F["CACHE"])
        for k in ("A", "B")}
for itl in (0.020, 0.040):
    for ttft in (0.1, 0.25, 0.5, 1.0):
        Q["good"].__globals__.update(TTFT=ttft, ITL=itl)  # the targets good() reads
        a, b = (Q["goodput"](runs[k], F["SECONDS"]) for k in "AB")
        print(f"TTFT {ttft:4.2f} s, ITL {1000 * itl:2.0f} ms: A {a:5.1f}/s, B {b:5.1f}/s, "
              f"B - A {b - a:+5.1f}")
