import itertools

import numpy as np


def random_mdp(rng, states=4, actions=2):
    P = rng.dirichlet(np.ones(states), size=(states, actions))
    r = rng.uniform(0.0, 1.0, size=(states, actions))
    return P, r


def evaluate(P, r, policy, gamma):
    states = np.arange(len(policy))
    return np.linalg.solve(np.eye(len(policy)) - gamma * P[states, policy], r[states, policy])


def all_values(P, r, gamma):
    policies = list(itertools.product(range(P.shape[1]), repeat=P.shape[0]))
    return policies, np.array([evaluate(P, r, np.array(p), gamma) for p in policies])


P, r = random_mdp(np.random.default_rng(0))
policies, values = all_values(P, r, 0.9)
print("policy        V(0)   V(1)   V(2)   V(3)")
for p, v in zip(policies, values, strict=True):
    print(p, " ".join(f"{x:6.3f}" for x in v))
print("best in each state:", [policies[i] for i in values.argmax(axis=0)])
tops = 0
for seed in range(1000):
    P, r = random_mdp(np.random.default_rng(seed))
    _, values = all_values(P, r, 0.9)
    tops += (values == values.max(axis=0)).all(axis=1).any()
print(f"random MDPs with one policy best in every state: {tops} of 1000")
