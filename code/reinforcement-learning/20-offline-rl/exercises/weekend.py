"""Weekend problem: the server room. Two states (0 cool, 1 hot), two actions (0 fan low, 1 fan high); fan low makes
the room hot, fan high cools it. Rewards: cool and low 0, cool and high -0.2, hot and low -1, hot and high -1.2;
gamma 0.9; the room starts hot. The thermostat turns the fan high when hot, low when cool, except that with chance
eps it leaves it high in a cool room."""
from itertools import combinations

import numpy as np

G = 0.9
R = np.array([[0.0, -0.2], [-1.0, -1.2]])
NEXT = np.array([[1, 0], [1, 0]])  # low -> hot, high -> cool, from either state
PAIRS = [(0, 0), (0, 1), (1, 0), (1, 1)]


def value(policy):
    """V of a deterministic policy (action per state), solved exactly."""
    P = np.zeros((2, 2))
    for s in range(2):
        P[s, NEXT[s, policy[s]]] = 1
    return np.linalg.solve(np.eye(2) - G * P, R[np.arange(2), policy])


def mu(eps):
    """The thermostat's long-run share of each pair (s, a)."""
    cool = 1 / (2 - eps)
    return {(0, 0): cool * (1 - eps), (0, 1): cool * eps, (1, 0): 0.0, (1, 1): 1 - cool}


def fitted(seen, constrained):
    """Fitted Q-iteration on a log that holds every transition of the pairs in `seen` (the MDP is deterministic, so
    one sample of a pair gives its exact target); unseen pairs keep 0. Constrained: max and argmax over seen pairs
    only; a state with no seen pair falls back to fan low."""
    q, mask = np.zeros((2, 2)), np.zeros((2, 2), bool)
    for s, a in seen:
        mask[s, a] = True
    allowed = mask if constrained else np.ones((2, 2), bool)
    for _ in range(200):
        v = np.where(allowed.any(1), np.where(allowed, q, -np.inf).max(1), 0.0)
        q = np.where(mask, R + G * v[NEXT], q)
    policy = np.where(allowed.any(1), np.where(allowed, q, -np.inf).argmax(1), 0)
    return q, policy


def exact_error(eps, n, constrained):
    """Expected V*(hot) - V(hot) of the greedy policy, over logs of n independent draws from mu, summed over which
    pairs are seen; P(exactly S seen) by inclusion-exclusion."""
    m, total = mu(eps), 0.0
    for k in range(5):
        for seen in combinations(PAIRS, k):
            unseen = [p for p in PAIRS if p not in seen]
            prob = sum((-1) ** j * (1 - sum(m[p] for p in unseen) - sum(m[p] for p in extra)) ** n
                       for j in range(len(seen) + 1) for extra in combinations(seen, j))
            total += prob * (V_STAR[1] - value(fitted(seen, constrained)[1])[1])
    return total


V_STAR = value(np.array([1, 1]))
print("Part I.")
print(f"V*: always high, V(cool) {V_STAR[0]:.3f}, V(hot) {V_STAR[1]:.3f}")
for name, policy in (("thermostat (eps 0)", [0, 1]), ("always low", [0, 0]), ("high when cool only", [1, 0])):
    print(f"{name}: V(cool) {value(np.array(policy))[0]:.3f}, V(hot) {value(np.array(policy))[1]:.3f}")
for eps in (0.1, 0.01, 0.001):
    m = mu(eps)
    print(f"eps {eps}: mu cool-low {m[0, 0]:.4f}, cool-high {m[0, 1]:.6f}, hot-low {m[1, 0]}, hot-high {m[1, 1]:.4f}; "
          f"concentrability of the optimal policy {max(0.9 / m[0, 1], 0.1 / m[1, 1]):,.1f}")

print("Part II. unconstrained, with every pair but hot-low seen:")
q, policy = fitted(PAIRS[:2] + PAIRS[3:], False)
print(f"Q cool {q[0].round(3)}, hot {q[1].round(3)}; greedy {policy}; V(hot) {value(policy)[1]:.3f}")
q, policy = fitted(PAIRS, False)
print(f"(with all four seen: greedy {policy}, V(hot) {value(policy)[1]:.3f})")

print("Part III. constrained:")
for seen in (PAIRS[:2] + PAIRS[3:], [PAIRS[0], PAIRS[3]]):
    q, policy = fitted(seen, True)
    print(f"seen {seen}: greedy {policy}, V(hot) {value(policy)[1]:.3f}, error {V_STAR[1] - value(policy)[1]:.3f}")
delta = V_STAR[1] - value(np.array([0, 1]))[1]
rng = np.random.default_rng(0)
for n in (10, 100, 300, 1000):
    m = mu(0.01)
    draws = rng.choice(4, size=(2000, n), p=[m[p] for p in PAIRS])
    sims = [V_STAR[1] - value(fitted([PAIRS[i] for i in set(row)], True)[1])[1] for row in draws]
    print(f"eps 0.01, n {n:4d}: expected error unconstrained {exact_error(0.01, n, False):.3f}, constrained "
          f"{exact_error(0.01, n, True):.4f} (simulated, 2,000 logs: {np.mean(sims):.4f}); "
          f"approximation {delta:.3f} exp(-n mu) = {delta * np.exp(-n * m[0, 1]):.4f}")

print("Part IV. a year of five-minute readings:")
n = 365 * 24 * 12
for eps in (0.001, 0.0001, 0.0):
    m = mu(eps)
    print(f"eps {eps}: n mu(cool, high) = {n * m[0, 1]:.1f}; expected error, constrained "
          f"{exact_error(eps, n, True):.3g}, unconstrained {exact_error(eps, n, False):.3f}")
for eps in (0.01, 0.001, 0.0001):
    concentrability = 0.9 * (2 - eps) / eps
    need = concentrability / 0.9 * np.log(delta / 0.01)  # n mu = n d / C, with d = 0.9 for (cool, high)
    print(f"eps {eps}: a log of {need:,.0f} readings ({need / 288:.1f} days) for an expected error of 0.01")
eps, s, count = 0.0001, 1, 0
for _ in range(n):  # the log as the thermostat writes it, one chain, not independent draws
    a = 1 if s == 1 or rng.random() < eps else 0
    count += (s, a) == (0, 1)
    s = NEXT[s, a]
print(f"one simulated year at eps 0.0001: cool-high seen {count} times, against n mu = {n * mu(eps)[0, 1]:.1f}")
