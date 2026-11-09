import numpy as np

LEFT, RIGHT = 0, 1


def river(S=6, up=0.3, slip=0.1, small=0.005, big=1.0):
    """A river of S states, in the style of RiverSwim: swimming left always works; swimming right moves up with
    probability up, slips back with probability slip, and otherwise stays. A small reward for swimming left at the left
    bank, a large one for swimming right at the right bank."""
    P, R = np.zeros((S, 2, S)), np.zeros((S, 2))
    for s in range(S):
        P[s, LEFT, max(s - 1, 0)] = 1.0
        P[s, RIGHT, min(s + 1, S - 1)] += up
        P[s, RIGHT, max(s - 1, 0)] += slip
        P[s, RIGHT, s] += 1 - up - slip
    R[0, LEFT], R[S - 1, RIGHT] = small, big
    return P, R


def optimal(P, R, H):
    """Q*_h for h = 0 .. H - 1 by backward induction over a horizon of H steps."""
    V, Qs = np.zeros(len(R)), []
    for _ in range(H):
        Q = R + P @ V
        V = Q.max(1)
        Qs.append(Q)
    return Qs[::-1]


def evaluate(P, R, policy, H, start=0):
    """The exact expected return of a policy[h, s] from the start state."""
    V, states = np.zeros(len(R)), np.arange(len(R))
    for h in reversed(range(H)):
        V = R[states, policy[h]] + P[states, policy[h]] @ V
    return V[start]


def greedy(Q, rng):
    """The greedy action at every step and state, ties broken at random."""
    return (Q + 1e-9 * rng.random(Q.shape)).argmax(-1)


def q_learning(P, R, H, episodes, eps=0.1, lr=0.1, seed=0):
    """Epsilon-greedy Q-learning with one table per step. Returns the regret of each episode's greedy policy and the
    number of steps spent at the right bank."""
    rng, S = np.random.default_rng(seed), len(R)
    Q, v_star = np.zeros((H + 1, S, 2)), optimal(P, R, H)[0].max(1)[0]
    regret, far = np.zeros(episodes), 0
    for k in range(episodes):
        policy = greedy(Q[:H], rng)
        regret[k] = v_star - evaluate(P, R, policy, H)
        s = 0
        for h in range(H):
            a = int(rng.integers(2)) if rng.random() < eps else policy[h, s]
            s2 = rng.choice(S, p=P[s, a])
            Q[h, s, a] += lr * (R[s, a] + Q[h + 1, s2].max() - Q[h, s, a])
            s, far = s2, far + (s2 == S - 1)
    return regret, far


def ucbvi(P, R, H, episodes, scale=1.0, delta=0.05, seed=0):
    """UCBVI with Azar, Osband and Munos's Hoeffding bonus 7 H L / sqrt(N(s, a)), times scale: value iteration on the
    empirical model plus the bonus, each Q capped at H and at its last value. Returns each episode's regret and the
    smallest bonus at the end."""
    rng, S = np.random.default_rng(seed), len(R)
    L = np.log(5 * S * 2 * episodes * H / delta)
    n, n_next = np.zeros((S, 2)), np.zeros((S, 2, S))
    Q_last, v_star, regret = np.full((H, S, 2), float(H)), optimal(P, R, H)[0].max(1)[0], np.zeros(episodes)
    for k in range(episodes):
        N = np.maximum(n, 1)
        P_hat, bonus = n_next / N[..., None], scale * 7 * H * L / np.sqrt(N)
        V, policy = np.zeros(S), np.zeros((H, S), int)
        for h in reversed(range(H)):  # one backward pass of optimistic value iteration
            Q = np.where(n > 0, np.minimum(np.minimum(Q_last[h], H), R + P_hat @ V + bonus), H)
            Q_last[h], policy[h], V = Q, greedy(Q, rng), Q.max(1)
        regret[k] = v_star - evaluate(P, R, policy, H)
        s = 0
        for h in range(H):
            a = policy[h, s]
            s2 = rng.choice(S, p=P[s, a])
            n[s, a], n_next[s, a, s2], s = n[s, a] + 1, n_next[s, a, s2] + 1, s2
    return regret, bonus.min()


def theorem_1(H, S, A, K, delta=0.05):
    """Azar, Osband and Munos's bound on UCBVI's regret after K episodes, holding with probability 1 - delta."""
    L = np.log(5 * H * S * A * K * H / delta)
    return 20 * H**1.5 * L * np.sqrt(S * A * K) + 250 * H**2 * S**2 * A * L**2


def slope(total, lo, hi):
    """The log-log slope of cumulative regret between episodes lo and hi: 1 is linear regret, 1/2 is square-root."""
    return np.log(total[hi - 1] / total[lo - 1]) / np.log(hi / lo)


def ucbvi_bf(P, R, H, episodes, delta=0.05, seed=0):
    """UCBVI with the paper's Bernstein-Freedman bonus: the empirical variance of the next value, a 1/N term, and a
    correction through the visit counts of the next states at the next step."""
    rng, (S, A) = np.random.default_rng(seed), R.shape
    L = np.log(5 * S * A * episodes * H / delta)
    n, n_next, n_step = np.zeros((S, A)), np.zeros((S, A, S)), np.zeros((H + 1, S))
    Q_last, v_star, regret = np.full((H, S, A), float(H)), optimal(P, R, H)[0].max(1)[0], np.zeros(episodes)
    for k in range(episodes):
        N = np.maximum(n, 1)
        P_hat, V, policy = n_next / N[..., None], np.zeros(S), np.zeros((H, S), int)
        for h in reversed(range(H)):
            var = np.maximum(P_hat @ V**2 - (P_hat @ V) ** 2, 0)
            third = P_hat @ np.minimum(100**2 * H**3 * S**2 * A * L**2 / np.maximum(n_step[h + 1], 1), H**2)
            bonus = np.sqrt(8 * L * var / N) + 14 * H * L / (3 * N) + np.sqrt(8 * third / N)
            Q = np.where(n > 0, np.minimum(np.minimum(Q_last[h], H), R + P_hat @ V + bonus), H)
            Q_last[h], policy[h], V = Q, greedy(Q, rng), Q.max(1)
        regret[k] = v_star - evaluate(P, R, policy, H)
        s = 0
        for h in range(H):
            a = policy[h, s]
            s2 = rng.choice(S, p=P[s, a])
            n[s, a], n_next[s, a, s2], n_step[h + 1, s2] = n[s, a] + 1, n_next[s, a, s2] + 1, n_step[h + 1, s2] + 1
            s = s2
    return regret


P, R = river()
total = np.cumsum(ucbvi_bf(P, R, 20, 10_000))
print(f"UCBVI, the Bernstein bonus: regret after 100, 1,000, 10,000 episodes {total[99]:,.0f}, {total[999]:,.0f}, "
      f"{total[-1]:,.0f}; last 1,000 episodes {total[-1] - total[-1001]:,.1f}; slope over 1,000-10,000 "
      f"{slope(total, 1000, 10_000):.2f}")
