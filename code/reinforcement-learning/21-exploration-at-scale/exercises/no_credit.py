"""Exercise 5: the count bonus with every Q starting at 0, no credit for untried pairs."""
from _load import load

ns = load("s03_count.py", [("start = beta * (N - rows) if optimism is None else np.full(N, optimism)",
                            "start = np.zeros(N) if optimism is None else np.full(N, optimism)")])
for N in (2, 3, 5, 10):
    first = ns["deep_sea"](N, *ns["count_agent"](N), cap=5000)
    print(f"N {N:2d}: {(first < 5000).sum():3d} of 100 seeds rewarded within 5,000 episodes; mean {first.mean():.1f}")
