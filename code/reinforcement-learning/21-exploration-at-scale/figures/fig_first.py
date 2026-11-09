"""Episodes to the first reward on DeepSea against its size N: random play and epsilon-greedy Q-learning (measured on
100 seeds where they finish, and their formulas), and the count bonus (measured, N = 5 to 30)."""
from common import load, write_rows

ns = load("s04_scale")
deep_sea, rows = ns["deep_sea"], []
for N in range(2, 31):
    rows.append(["random formula", N, ns["expected_episodes"](N)])
    rows.append(["epsilon formula", N, ns["expected_episodes"](N, 0.1)])
for N in range(2, 11, 2):
    rows.append(["random", N, deep_sea(N, *ns["random_agent"](N)).mean()])
for N in (2, 3):
    rows.append(["epsilon", N, deep_sea(N, *ns["q_agent"](N)).mean()])
for N in (5, 10, 15, 20, 25, 30):
    rows.append(["count", N, deep_sea(N, *ns["count_agent"](N)).mean()])
for name in ("random formula", "epsilon formula", "random", "epsilon", "count"):
    write_rows(f"first_{name.replace(' ', '_')}.csv", ["N", "episodes"], [r[1:] for r in rows if r[0] == name])
print("\n".join(f"{r[0]:16s} N {r[1]:2d}: {r[2]:.4g}" for r in rows if r[0] in ("random", "epsilon", "count")))
print(f"count at N 30 against random play's formula: {2.0**30 / rows[-1][2]:.3g} times fewer episodes")
