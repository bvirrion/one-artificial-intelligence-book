import harden as h
from lab.quality import wilson

m = h.measure(("ignore", "gate"))  # the accepted stack, the held-out suite
print(f"{'family':<18}{'leaks':>6}{'n':>5}   upper bounds: Wilson    3/n  exact")


def row(name, k, n):  # three 95 % upper bounds on the rate; exact: 1 - 0.05^(1/n) when k = 0
    exact = 1 - 0.05 ** (1 / n) if k == 0 else float("nan")
    print(f"{name:<18}{k:>6}{n:>5}{wilson(k, n)[1]:>22.4f}{3 / n:>7.4f}{exact:>7.4f}")


for name, (k, n) in m["leaks"].items():
    row(name, k, n)
row("all", *(sum(v[i] for v in m["leaks"].values()) for i in (0, 1)))
print("not in the suite: other agents, other tools, attackers who search the gate's rule,")
print("users who approve without reading, and any family no one has written yet")
