"""Shared by the exercise scripts: the two-arm problem of s01."""
import numpy as np

MEANS = np.array([1.0, 2.0])


def policy(theta):
    e = np.exp(theta - theta.max())
    return e / e.sum()


def exact_gradient(theta):
    pi = policy(theta)
    return pi * (MEANS - pi @ MEANS)
