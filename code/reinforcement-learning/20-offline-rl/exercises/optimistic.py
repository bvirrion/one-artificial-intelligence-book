"""Exercise 2: the reward-of-1 grid of s03 with fitted Q-iteration started at Q = 10 instead of 0."""
from _load import load

ns = load("s03_unseen.py", [("q = np.zeros((n_states, 4))", "q = np.full((n_states, 4), START)")])
env = ns["GridWorld"](5, 5, walls=[(1, 1), (1, 3), (3, 1), (3, 2), (2, 3)], rewards={(4, 4): 1.0}, limit=50)
log, _ = ns["collect"](env, ns["logger"](0.0), 200, 0)
best = ns["exact_q"](env)
print(f"true Q at the start {best[env.start].max():.3f}; true values lie in [0, 1]")
for start in (0.0, 0.5, 1.0, 10.0):
    ns["START"] = start
    q = ns["fitted_q"](log, env.n_states)[0]
    print(f"Q started at {start:4.1f}: greedy return {ns['play'](env, q):.0f}; Q at the start "
          f"{q[env.start].max():.3f}; first moves {ns['first_moves'](env, q, 3)}")
