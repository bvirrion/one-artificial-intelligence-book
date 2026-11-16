"""Every number printed in the answers to Book 20, chapter 22 (Tabular Reinforcement Learning): values by linear solve,
the cliff's exploring policies solved exactly, and seeded runs of the bandits, the random walk and the lock."""

import math

import numpy as np
from scipy import integrate, optimize, stats

NONNUMERIC = {}


def solve(P, r, gamma):
    return np.linalg.solve(np.eye(len(r)) - gamma * P, r)


# The 4 x 12 cliff: start (3, 0), goal (3, 11), cliff cells (3, 1..10); moves up, right, down, left.
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
START, GOAL = (3, 0), (3, 11)
LIVE = [(r, c) for r in range(4) for c in range(12) if not ((r, c) == GOAL or (r == 3 and 0 < c < 11))]
INDEX = {s: i for i, s in enumerate(LIVE)}


def move(s, a, fall=100):
    r, c = min(max(s[0] + MOVES[a][0], 0), 3), min(max(s[1] + MOVES[a][1], 0), 11)
    if r == 3 and 0 < c < 11:
        return -fall, START
    return -1, (r, c)


def route(row):
    """Greedy actions of the route that climbs to `row`, runs right along it and comes down in the last column."""

    def act(s):
        if s == START:
            return 0
        if s[1] == 11:
            return 2
        if s[0] > row:
            return 0
        return 2 if s[0] < row else 1

    return {s: act(s) for s in LIVE}


def evaluate(greedy, eps, fall=100):
    n = len(LIVE)
    P, rew = np.zeros((n, n)), np.zeros(n)
    for s in LIVE:
        for a in range(4):
            pa = (1 - eps) * (a == greedy[s]) + eps / 4
            rr, t = move(s, a, fall)
            rew[INDEX[s]] += pa * rr
            if t != GOAL:
                P[INDEX[s], INDEX[t]] += pa
    return solve(P, rew, 1.0)


def qvalue(V, s, a, fall=100):
    rr, t = move(s, a, fall)
    return rr + (0.0 if t == GOAL else V[INDEX[t]])


def start_value(greedy, eps, fall=100):
    return evaluate(greedy, eps, fall)[INDEX[START]]


def best_soft(eps):
    greedy = route(0)
    while True:
        V = evaluate(greedy, eps)
        new = {s: int(np.argmax([qvalue(V, s, a) for a in range(4)])) for s in LIVE}
        if new == greedy:
            return greedy, V[INDEX[START]]
        greedy = new


def path_rows(greedy):
    s, rows = START, set()
    while s != GOAL:
        rows.add(s[0])
        s = move(s, greedy[s])[1]
    return rows, s


def slope_terms(greedy, fall=100):
    V = evaluate(greedy, 0.0, fall)
    s, terms = START, []
    while s != GOAL:
        terms.append(np.mean([qvalue(V, s, a, fall) for a in range(4)]) - V[INDEX[s]])
        s = move(s, greedy[s])[1]
    return terms


def test_q1():
    for gamma, va, vb in ((0.9, 10.53, 9.47), (0.99, 100.50, 99.50)):
        V = solve(np.array([[0.0, 1], [1, 0]]), np.array([2.0, 0]), gamma)
        assert [round(v, 2) for v in V] == [va, vb]
    assert round(2 / 1.9, 2) == 1.05 and math.isclose(solve(np.array([[0.0, 1], [1, 0]]), np.array([2.0, 2]), 0.9)[0], 20)


def test_q2():
    assert round(0.99**100, 3) == 0.366 and round(math.log(0.5) / math.log(0.99), 2) == 68.97
    assert f"{0.9**100:.1e}" == "2.7e-05" and round(math.log(0.5) / math.log(0.9), 2) == 6.58
    assert round(1 / (1 - 0.99)) == 100 and round(1 / (1 - 0.9)) == 10
    assert round(0.69 / 0.01) == 69 and round((1 / 3) ** (1 / 300), 4) == 0.9963
    assert round(0.5 ** (1 / 1000), 5) == 0.99931


def test_q3():
    assert math.isclose(2 + 0.1 * (1 + 0.9 * 3 - 2), 2.17) and math.isclose(2 + 0.1 * (5 - 2), 2.3)
    assert math.isclose(1 + 0.9 * 3, 3.7)


def test_q4():
    nxt, gamma, alpha = np.array([2.0, 4, -1]), 0.9, 0.5
    probs = np.full(3, 0.3 / 3)
    probs[np.argmax(nxt)] += 0.7
    targets = {"q": gamma * nxt.max(), "sarsa": gamma * nxt[2], "expected": gamma * probs @ nxt}
    new = {k: 1 + alpha * (t - 1) for k, t in targets.items()}
    assert math.isclose(probs.max(), 0.8) and math.isclose(probs @ nxt, 3.3)
    assert [round(new[k], 3) for k in ("q", "sarsa", "expected")] == [2.3, 0.05, 1.985]
    assert math.isclose(1 + alpha * (gamma * 4 - 1), 2.3)


def test_q5():
    assert math.isclose(0.9 + 0.1 / 10, 0.91) and math.isclose(0.1 / 10, 0.01)
    assert math.isclose(9 * 0.01 * 0.5, 0.045) and round(0.045 * 10_000) == 450 and round(0.45 * 0.05 * 10_000) == 225


def test_q6():
    def index(mean, n, t):
        return mean + math.sqrt(2 * math.log(t) / n)

    assert round(index(0.6, 10, 100), 3) == 1.560 and round(index(0.7, 50, 100), 3) == 1.129
    assert round(index(0.6, 10, 100) - index(0.7, 50, 100), 2) == 0.43
    t, n1 = 100, 10
    while index(0.6, n1, t) >= index(0.7, 50, t):
        t, n1 = t + 1, n1 + 1
    assert 24 <= n1 - 10 <= 60
    assert round(math.sqrt(2 * math.log(1000) / 10), 2) == 1.18 and round(math.log(1000), 2) == 6.91


def three_states(gamma, go):
    P = np.zeros((3, 3))
    r = np.zeros(3)
    if go:
        P[0, 1] = 1
    else:
        P[0, 0], r[0] = 1, 1.0
    P[1, 2] = 1
    P[2, 0], r[2] = 1, 10.0
    return solve(P, r, gamma)


def test_q7():
    assert round(three_states(0.9, False)[0], 2) == 10 and round(three_states(0.9, True)[0], 2) == 29.89
    tie = optimize.brentq(lambda g: three_states(g, True)[0] - three_states(g, False)[0], 0.1, 0.9)
    assert math.isclose(tie, (1 + math.sqrt(37)) / 18) and round(tie, 4) == 0.3935
    assert round(1 / (1 - tie), 2) == 1.65 and round(three_states(0.99, True)[0]) == 330


def corridor(slip, gamma=0.9, n=5):
    P, r = np.zeros((n, n)), np.zeros(n)
    for s in range(n):
        for d, pr in ((1, 1 - slip), (-1, slip)):
            t = s + d
            if t == n:
                r[s] += pr
            else:
                P[s, max(t, 0)] += pr
    return solve(P, r, gamma)


def test_q8():
    assert [round(v, 3) for v in corridor(0.2)] == [0.513, 0.584, 0.683, 0.803, 0.945]
    assert np.allclose(corridor(0.0), [0.9**4, 0.9**3, 0.81, 0.9, 1])
    loss = corridor(0.0) - corridor(0.2)
    assert round(loss[4], 3) == 0.055 and round(loss[0], 3) == 0.143 and loss[0] / corridor(0.0)[0] > 0.2
    assert np.allclose(corridor(0.2, gamma=1.0), 1)


def test_q9():
    returns = [1 + 0 + 2 + 3, 2 + 3]
    assert returns == [6, 5] and np.mean(returns) == 5.5
    assert np.mean([6, 2]) == 4 and round(np.mean([6, 5, 2]), 2) == 4.33
    assert round(np.mean([6, 2, 9]), 2) == 5.67 and np.mean([6, 5, 2, 9]) == 5.5


def chain(n, alpha, episodes, reverse=False, length=10):
    V, first = np.zeros(length + 1), []
    for _ in range(episodes):
        for i in range(length - 1, -1, -1) if reverse else range(length):
            k = min(n, length - i)
            V[i] += alpha * ((1.0 if i + k == length else 0.0) + (V[i + k] if i + k < length else 0.0) - V[i])
        first.append(V[0])
    return first


def test_q10():
    waits = {n: next(i + 1 for i, v in enumerate(chain(n, 1.0, 12)) if v > 0) for n in (1, 3, 5, 10)}
    assert waits == {1: 10, 3: 4, 5: 2, 10: 1}
    half = chain(1, 0.5, 20)
    assert half[9] == 2**-10 == stats.binom.sf(9, 10, 0.5) and round(half[19], 3) == 0.588
    assert math.isclose(half[19], stats.binom.sf(9, 20, 0.5))
    assert chain(1, 1.0, 1, reverse=True)[0] == 1 and chain(1, 0.5, 1, reverse=True)[0] == 2**-10


def random_walk(method, alpha, seed, episodes=100, n=9):
    rng = np.random.default_rng(seed)
    V = np.full(n + 2, 0.5)
    V[0] = V[n + 1] = 0.0
    for _ in range(episodes):
        traj = [(n + 1) // 2]
        while 0 < traj[-1] < n + 1:
            traj.append(traj[-1] + (1 if rng.random() < 0.5 else -1))
        outcome = 1.0 if traj[-1] == n + 1 else 0.0
        for x, y in zip(traj[:-1], traj[1:], strict=True):
            if method == "mc":
                V[x] += alpha * (outcome - V[x])
            else:
                V[x] += alpha * ((1.0 if y == n + 1 else 0.0) + V[y] - V[x])
    return math.sqrt(((V[1 : n + 1] - np.arange(1, n + 1) / (n + 1)) ** 2).mean())


def test_q11():
    rms = {
        (m, a): np.mean([random_walk(m, a, s) for s in range(100)])
        for m, a in (("td", 0.02), ("td", 0.05), ("td", 0.075), ("td", 0.1), ("td", 0.15))
        + (("mc", 0.01), ("mc", 0.015), ("mc", 0.02))
    }
    assert round(rms["td", 0.05], 3) == 0.044 and round(rms["td", 0.1], 3) == 0.043
    assert round(rms["mc", 0.01], 3) == 0.104 and round(rms["mc", 0.02], 3) == 0.104
    assert round(rms["td", 0.075], 3) == 0.033 and round(rms["mc", 0.015], 3) == 0.099
    assert round(rms["td", 0.02], 3) == 0.132 and round(rms["td", 0.15], 3) == 0.060
    assert round(math.sqrt(sum((k - 5) ** 2 for k in range(1, 10)) / 9) / 10, 3) == 0.258


def p_first_beats(a, b):
    return integrate.quad(lambda x: stats.beta.pdf(x, *a) * stats.beta.cdf(x, *b), 0, 1)[0]


def test_q12():
    assert round(4 / 6, 3) == 0.667 and round(31 / 52, 3) == 0.596
    assert round(p_first_beats((4, 2), (31, 21)), 3) == 0.660 and round(p_first_beats((4, 2), (1, 1)), 3) == 0.667
    assert round(stats.beta(4, 2).std(), 3) == 0.178 and round(stats.beta(31, 21).std(), 3) == 0.067
    assert round(p_first_beats((31, 11), (31, 21)), 2) == 0.93


def test_q13():
    emax = integrate.quad(lambda x: x * 10 * stats.norm.pdf(x) * stats.norm.cdf(x) ** 9, -10, 10)[0]
    assert round(emax, 3) == 1.539 and round(emax / math.sqrt(5), 3) == 0.688
    rng = np.random.default_rng(0)
    means = rng.standard_normal((100_000, 10, 5)).mean(2)
    other = rng.standard_normal((100_000, 10, 5)).mean(2)
    assert round(means.max(1).mean(), 3) == 0.688
    double = other[np.arange(100_000), means.argmax(1)].mean()
    assert f"{double:.0e}" == "-1e-04" and round(emax / math.sqrt(50), 3) == 0.218


def test_q14():
    stay = three_states(0.9, False)
    assert [round(v, 2) for v in stay] == [10, 17.1, 19]
    q_stay, q_go = 1 + 0.9 * stay[0], 0.9 * stay[1]
    assert round(q_stay, 2) == 10 and round(q_go, 2) == 15.39
    go = three_states(0.9, True)
    assert [round(v, 2) for v in go] == [29.89, 33.21, 36.90] and round(1 + 0.9 * go[0], 2) == 27.90
    low = three_states(0.3, True)
    assert round(low[0], 3) == 0.925 and round(1 + 0.3 * low[0], 2) == 1.28 and round(0.09 * 10, 1) == 0.9


def test_q15():
    values = {(row, eps): start_value(route(row), eps) for row in (2, 1, 0) for eps in (0.0, 0.01, 0.1)}
    assert [values[row, 0.0] for row in (2, 1, 0)] == [-13, -15, -17] and len(LIVE) == 37
    assert [round(values[row, 0.01], 2) for row in (2, 1, 0)] == [-16.11, -15.47, -17.46]
    assert [round(values[row, 0.1], 2) for row in (2, 1, 0)] == [-51.81, -21.05, -22.27]
    greedy, v = best_soft(0.1)
    assert round(v, 2) == -20.71 and path_rows(greedy)[0] == {1, 2, 3}
    assert sum(1 for s in LIVE if s[0] == 1 and greedy[s] == 1) == 11
    # Q-learning: epsilon-greedy around the optimal table of the problem without exploration
    V = np.zeros(len(LIVE))
    for _ in range(200):
        V = np.array([max(qvalue(V, s, a) for a in range(4)) for s in LIVE])
    qgreedy = {s: int(np.argmax([qvalue(V, s, a) for a in range(4)])) for s in LIVE}
    assert V[INDEX[START]] == -13 and path_rows(qgreedy)[0] == {2, 3}
    edge = route(2)
    assert all(qvalue(V, s, edge[s]) == V[INDEX[s]] for s in LIVE)
    assert round(start_value(qgreedy, 0.1)) == -46 and round(start_value(edge, 0.1)) == -52


def bandit(alg, seed, T=10_000, mu=(0.5, 0.6), eps=0.1):
    rng = np.random.default_rng(seed)
    n, s, regret = np.zeros(2), np.zeros(2), 0.0
    for t in range(1, T + 1):
        if alg == "eps":
            explore = rng.random() < eps or n.min() == 0
            a = int(rng.integers(2)) if explore else int(np.argmax(s / np.maximum(n, 1)))
        elif alg == "ucb":
            a = int(np.argmin(n)) if n.min() == 0 else int(np.argmax(s / n + np.sqrt(2 * math.log(t) / n)))
        else:
            a = int(np.argmax(rng.beta(s + 1, n - s + 1)))
        n[a] += 1
        s[a] += float(rng.random() < mu[a])
        regret += mu[1] - mu[a]
    return regret


def test_q16():
    kl = 0.5 * math.log(0.5 / 0.6) + 0.5 * math.log(0.5 / 0.4)
    bound = 0.1 * math.log(10_000) / kl
    assert round(kl, 4) == 0.0204 and round(bound, 1) == 45.1
    regrets = {alg: np.array([bandit(alg, seed) for seed in range(100)]) for alg in ("eps", "ucb", "ts")}
    assert [round(regrets[a].mean(), 1) for a in ("eps", "ucb", "ts")] == [62.5, 86.0, 18.0]
    assert regrets["ts"].mean() < bound < regrets["ucb"].mean() < 2 * bound
    assert [round(v) for v in np.percentile(regrets["ts"], [10, 90])] == [5, 32]
    assert math.isclose(0.1 * 0.1 * 10_000 / 2, 50) and math.isclose(0.1 * 0.1 * 1e5 / 2, 500)


def test_q17():
    lam, gamma = 0.9, 0.9
    weights = (1 - lam) * lam ** np.arange(10_000)
    assert round((np.arange(1, 10_001) * weights).sum(), 6) == 10 and round(weights[10:].sum(), 3) == 0.349
    assert round(lam**4, 3) == 0.656
    rng = np.random.default_rng(0)
    T, lam2 = 8, 0.8
    r = rng.standard_normal(T)
    V = np.append(rng.standard_normal(T), 0.0)

    def nstep(n):
        k = min(n, T)
        return sum(gamma**i * r[i] for i in range(k)) + gamma**k * V[k]

    lam_return = (1 - lam2) * sum(lam2 ** (n - 1) * nstep(n) for n in range(1, T)) + lam2 ** (T - 1) * nstep(T)
    deltas = [r[t] + gamma * V[t + 1] - V[t] for t in range(T)]
    traced = sum((gamma * lam2) ** k * deltas[k] for k in range(T))
    assert math.isclose(lam_return - V[0], traced) and round(traced, 4) == 0.7749
    assert math.isclose(1 / (1 - 0.8), 5)


def lock_random(N, rng):
    s, t = 0, 0
    while s < N:
        t += 1
        s = s + 1 if rng.random() < 0.5 else 0
    return t


def lock_optimistic(N, seed, gamma=0.9):
    rng = np.random.default_rng(seed)
    Q, s, t = np.ones((N, 2)), 0, 0
    while True:
        t += 1
        a = int(rng.integers(2)) if Q[s, 0] == Q[s, 1] else int(np.argmax(Q[s]))
        if a == 1:
            if s == N - 1:
                return t
            Q[s, 1] = gamma * Q[s + 1].max()
            s += 1
        else:
            Q[s, 0] = gamma * Q[0].max()
            s = 0


def test_q18():
    def expected(N):
        # T_k = 1 + T_{k+1}/2 + T_0/2, T_N = 0, solved as a linear system
        A, b = np.eye(N + 1), np.ones(N + 1)
        for k in range(N):
            A[k, k + 1] -= 0.5
            A[k, 0] -= 0.5
        b[N] = 0
        return np.linalg.solve(A, b)[0]

    assert round(expected(10)) == 2046 == 2**11 - 2 and round(expected(20)) == 2_097_150
    rng = np.random.default_rng(0)
    sample = [lock_random(10, rng) for _ in range(10_000)]
    assert round(np.mean(sample)) == 2063 and abs(np.mean(sample) - 2046) < np.std(sample) / 100
    times = {N: np.mean([lock_optimistic(N, seed) for seed in range(200)]) for N in (5, 10, 20, 40)}
    assert [round(times[N]) for N in (5, 10, 20, 40)] == [19, 70, 290, 1153]
    assert all(0.69 < times[N] / N**2 < 0.76 for N in (10, 20, 40)) and 2**31 - 2 > 2.1e9


def test_q19():
    w = 2.0**10
    assert w == 1024 and math.isclose(w * (1 / w), 1) and w * w * (1 / w) - 1 == 1023
    assert round(math.sqrt(1023 / 1000), 2) == 1.01
    rng = np.random.default_rng(0)
    estimates, empty = [], 0
    for _ in range(1000):
        matches = (rng.random((1000, 10)) < 0.5).all(1)
        estimates.append((matches * w).mean())
        empty += matches.sum() == 0
    assert round(np.std(estimates), 2) == 0.99 and empty / 1000 == 0.351
    assert round((1 - 1 / 1024) ** 1000, 3) == 0.376 and 2.0**20 - 1 > 1e6


def test_q20():
    edge, second, top = (slope_terms(route(row)) for row in (2, 1, 0))
    assert sum(edge) == -304.25 and sum(second) == -45.5 and sum(top) == -45.5
    assert edge[0] == second[0] == top[0] == -25.5 and edge[1] == edge[-1] == -1.25
    assert [(k - 117) / 4 for k in range(11, 1, -1)] == edge[2:-1]
    assert all(-1.75 <= t <= -0.75 for t in second[1:])
    h = 1e-6
    for terms, row in ((edge, 2), (second, 1)):
        assert math.isclose((start_value(route(row), h) - start_value(route(row), 0)) / h, sum(terms), rel_tol=1e-4)
    predicted = 2 / (304.25 - 45.5)
    exact = optimize.brentq(lambda e: start_value(route(2), e) - start_value(route(1), e), 1e-4, 0.2)
    upper = optimize.brentq(lambda e: start_value(route(1), e) - start_value(route(0), e), 0.05, 0.3)
    assert round(predicted, 4) == 0.0077 and round(exact, 4) == 0.0076 and round(upper, 3) == 0.153
    assert sum(slope_terms(route(2), fall=50)) == -(11 * 50 + 107) / 4 - 2.5 == -166.75
    assert sum(slope_terms(route(1), fall=50)) == -33
    exact50 = optimize.brentq(lambda e: start_value(route(2), e, 50) - start_value(route(1), e, 50), 1e-4, 0.2)
    assert round(2 / 133.75, 3) == 0.015 and round(exact50, 4) == 0.0145
