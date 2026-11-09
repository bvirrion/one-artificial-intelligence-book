"""Exercise 3: both importance-sampling estimates of one short logged episode, term by term (horizon 4)."""
from _load import load

ns = load("s09_importance.py")
env = ns["grid"]()
pi, beta = ns["soft_greedy"](ns["exact_q"](env)), ns["logger_probs"](env.n_states, 0.3)
log, _ = ns["collect"](env, ns["logger"](0.3), 1, 1)
steps = [(s, a, r) for s, a, r, *_ in log[:4]]
ratio, ret, pd = 1.0, 0.0, 0.0
for t, (s, a, r) in enumerate(steps):
    ratio *= pi[s, a] / beta[s, a]
    ret, pd = ret + ns["GAMMA"] ** t * r, pd + ns["GAMMA"] ** t * r * ratio
    print(f"t {t}: cell {divmod(s, 5)} move {'URDL'[a]} reward {r}; pi {pi[s, a]:.3f} beta {beta[s, a]:.3f}; "
          f"product of ratios {ratio:.3f}")
print(f"discounted return {ret:.4f}; ordinary IS {ratio * ret:.4f}; per-decision IS {pd:.4f}")
print(f"check: {ns['importance']([steps], pi, beta, 4)}")
