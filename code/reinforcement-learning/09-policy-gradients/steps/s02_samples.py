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


def sampled_gradient(theta, n, rng):
    """The log-derivative form: the mean of r * grad log pi(a) over n sampled pulls."""
    pi = policy(theta)
    a = rng.choice(2, size=n, p=pi)
    r = rng.normal(MEANS[a], 1.0)
    score = np.eye(2)[a] - pi  # the gradient of log pi(a) for a softmax
    return (r[:, None] * score).mean(axis=0)


rng = np.random.default_rng(0)
theta = np.array([2.0, 0.0])
print(f"exact gradient {exact_gradient(theta).round(4)}; 1000 estimates per row")
print("pulls    mean estimate        RMS error   RMS error x sqrt(pulls)")
for n in (1, 10, 100, 1000, 10000):
    est = np.array([sampled_gradient(theta, n, rng) for _ in range(1000)])
    rms = np.sqrt(((est - exact_gradient(theta)) ** 2).sum(axis=1).mean())
    print(f"{n:5d}  {str(est.mean(axis=0).round(4)):>18s}  {rms:10.4f}  {rms * np.sqrt(n):12.3f}")
