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


theta = np.array([2.0, 0.0])  # starts out preferring the worse arm
print("step  pi(better arm)      J")
for step in range(301):
    if step in (0, 5, 10, 20, 50, 100, 300):
        print(f"{step:4d}  {policy(theta)[1]:14.3f}  {expected_return(theta):5.3f}")
    theta += exact_gradient(theta)
