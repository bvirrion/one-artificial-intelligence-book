import numpy as np

MEANS = np.array([1.0, 2.0])  # the expected reward of each arm


def policy(theta):
    """Softmax over the two arms."""
    e = np.exp(theta - theta.max())
    return e / e.sum()


def expected_return(theta):
    return policy(theta) @ MEANS


def exact_gradient(theta):
    """dJ/dtheta_k = pi_k (mu_k - J): raise each arm by how much it beats the average."""
    pi = policy(theta)
    return pi * (MEANS - pi @ MEANS)


def sampled_gradient(theta, n, rng, baseline):
    """The log-derivative form, with a baseline b subtracted from each reward."""
    pi = policy(theta)
    a = rng.choice(2, size=n, p=pi)
    r = rng.normal(MEANS[a], 1.0)
    score = np.eye(2)[a] - pi  # the gradient of log pi(a) for a softmax
    return ((r - baseline(a))[:, None] * score).mean(axis=0)


rng = np.random.default_rng(0)
theta = np.array([2.0, 0.0])
baselines = {"none": lambda a: 0.0, "the mean reward J": lambda a: expected_return(theta),
             "the pulled arm's mean": lambda a: MEANS[a]}
print(f"exact gradient {exact_gradient(theta).round(4)}; 1000 estimates of 100 pulls each")
for name, b in baselines.items():
    est = np.array([sampled_gradient(theta, 100, rng, b) for _ in range(1000)])
    print(f"baseline {name:22s} mean {str(est.mean(axis=0).round(4)):>18s}   variance {est.var(axis=0).sum():.5f}")
