"""Exercise 5: CFR+, with regrets floored at zero after every update and later iterations weighted more in the average,
against vanilla CFR on Kuhn poker."""
from _load import load

OLD = ("        regret[k][0] += reach[1 - me] * sign * (vb - v)  # counterfactual: weighted by the others' reach only\n"
       "        regret[k][1] += reach[1 - me] * sign * (vp - v)\n"
       "        bets[k] += reach[me] * s[k]  # the average strategy weights by one's own reach\n"
       "        visits[k] += reach[me]\n")
NEW = ("        regret[k][0] = max(regret[k][0] + reach[1 - me] * sign * (vb - v), 0.0)\n"
       "        regret[k][1] = max(regret[k][1] + reach[1 - me] * sign * (vp - v), 0.0)\n"
       "        bets[k] += weight[0] * reach[me] * s[k]\n"
       "        visits[k] += weight[0] * reach[me]\n")
LOOP = ("    for t in range(1, iterations + 1):\n        s = {}",
        "    weight = [1.0]\n    for t in range(1, iterations + 1):\n        weight[0] = t\n        s = {}")
vanilla = load("s08_cfr.py")
plus = load("s08_cfr.py", [(OLD, NEW), LOOP])
for name, m in (("vanilla CFR", vanilla), ("CFR+", plus)):
    _, seen = m["cfr"](1000, checkpoints=(10, 100, 1000))
    print(f"{name:11s}: " + ", ".join(f"iteration {t}: average {m['exploitability'](a):.4f}"
                                      for t, (_, a) in seen.items()))
