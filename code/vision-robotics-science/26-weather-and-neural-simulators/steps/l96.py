"""Ch. 26's atmosphere: the Lorenz-96 model, 40 variables on a ring, a toy of one latitude
circle invented by Lorenz to study predictability. Each variable is pushed by its
neighbours (a quadratic term that moves energy around the ring), damped, and forced:

    dx_i/dt = (x_{i+1} - x_{i-2}) x_{i-1} - x_i + F,  F = 8, indices modulo 40.

One time unit is about five days of real atmospheric error growth, so a step of 0.05 is
called six hours and 0.2 a day, as Lorenz did.

    tendency(x, forcing=8.0) -> dx/dt for any number of states (..., 40)
    rk4(x, dt, forcing=8.0) -> one fourth-order Runge-Kutta step
    run(x0, steps, dt=0.05, inner=10) -> (steps + 1, ..., 40) states every dt, each made
        of `inner` RK4 steps: the truth
    coarse(x, dt=0.05) -> 0.05 ahead by three forward-Euler steps, with the forcing taken
        as 7: the chapter's numerical forecast model, coarse and with imperfect physics
    attractor(seed, n=1) -> n states on the attractor, after a spin-up of 20 units
"""
import numpy as np

N, FORCING, DT = 40, 8.0, 0.05


def tendency(x, forcing=FORCING):
    return (np.roll(x, -1, -1) - np.roll(x, 2, -1)) * np.roll(x, 1, -1) - x + forcing


def rk4(x, dt, forcing=FORCING):
    k1 = tendency(x, forcing)
    k2 = tendency(x + dt / 2 * k1, forcing)
    k3 = tendency(x + dt / 2 * k2, forcing)
    k4 = tendency(x + dt * k3, forcing)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def run(x0, steps, dt=DT, inner=10):
    out = [np.asarray(x0, float)]
    for _ in range(steps):
        x = out[-1]
        for _ in range(inner):
            x = rk4(x, dt / inner)
        out.append(x)
    return np.stack(out)


def coarse(x, dt=DT, forcing=7.0, inner=3):
    for _ in range(inner):
        x = x + dt / inner * tendency(x, forcing)
    return x


def attractor(seed, n=1):
    rng = np.random.default_rng([seed, 26])
    x = FORCING + rng.normal(0, 1, (n, N))
    return run(x, 400)[-1]
