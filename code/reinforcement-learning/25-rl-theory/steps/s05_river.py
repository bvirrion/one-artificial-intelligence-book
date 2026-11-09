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


P, R = river()
H = 20
print(f"6 states, horizon {H}: V* from the left bank {optimal(P, R, H)[0].max(1)[0]:.3f}; always left "
      f"{evaluate(P, R, np.zeros((H, 6), int), H):.3f}; always right {evaluate(P, R, np.ones((H, 6), int), H):.3f}")
for seed in range(3):
    regret, far = q_learning(P, R, H, 10_000, seed=seed)
    print(f"epsilon-greedy Q-learning, seed {seed}: regret after 10,000 episodes {regret.sum():,.0f}; "
          f"steps at the right bank {far} of 200,000")
