"""Exercise 4: epsilon-greedy Q-learning at N = 5 for three values of epsilon, against (2 / eps)^N."""
from _load import load

ns = load("s02_formula.py")
N = 5
for eps in (0.1, 0.5, 1.0):
    first = ns["deep_sea"](N, *ns["q_agent"](N, eps=eps), cap=30_000)
    print(f"eps {eps}: mean {first.mean():8.1f} episodes, {(first == 30_000).sum()} seeds capped; "
          f"(2 / eps)^N = {ns['expected_episodes'](N, eps):,.0f}")
