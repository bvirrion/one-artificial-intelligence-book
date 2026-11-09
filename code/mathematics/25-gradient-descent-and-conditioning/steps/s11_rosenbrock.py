"""A curved valley: fixed rates against a backtracking line search."""
import numpy as np


def f(v):
    return (1 - v[0]) ** 2 + 100 * (v[1] - v[0] ** 2) ** 2


def grad(v):
    return np.array([-2 * (1 - v[0]) - 400 * v[0] * (v[1] - v[0] ** 2), 200 * (v[1] - v[0] ** 2)])


def solve(step, start=(-1.2, 1.0), budget=50_000):
    """Run until f < 1e-8; return the steps taken (None if over budget), evaluations of f, and the point."""
    v, state, evaluations = np.array(start), {"rate": 1.0}, 0
    for t in range(budget):
        if f(v) < 1e-8:
            return t, evaluations, v
        v, used = step(v, state)
        evaluations += used
    return None, evaluations, v


def fixed(rate):
    return lambda v, state: (v - rate * grad(v), 0)


def backtracking(v, state, shrink=0.5, enough=1e-4):
    """Start from twice the last rate; halve until f falls by `enough` times what the slope promised."""
    g, fv, rate, used = grad(v), f(v), min(2 * state["rate"], 1.0), 1
    while f(v - rate * g) > fv - enough * rate * (g @ g):
        rate, used = rate * shrink, used + 1
    state["rate"] = rate
    return v - rate * g, used


if __name__ == "__main__":
    for rate in (0.001, 0.002, 0.0025):
        steps, _, v = solve(fixed(rate))
        print(f"fixed rate {rate}: steps to f < 1e-8: {steps}   f at the end {f(v):.2e}")
    steps, evaluations, v = solve(backtracking)
    print(f"backtracking: {steps} steps, {evaluations} evaluations of f, at {np.round(v, 4)}")
