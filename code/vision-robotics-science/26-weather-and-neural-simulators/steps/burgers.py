"""Ch. 26's fluid: the viscous Burgers equation on a ring of length 2 pi,

    u_t + u u_x = nu u_xx,

the simplest equation in which a smooth wave steepens into a front, a shock smoothed
over a width of about nu / (jump in u). Solved by a pseudo-spectral method: derivatives
in Fourier space, the product in real space with the top third of the modes zeroed
(dealiasing), viscosity exactly through an integrating factor, and fourth-order
Runge-Kutta in time. Everything is generated.

    initial(seed, n=1024) -> a random smooth start: modes 1 to 4, amplitudes falling as 1/k
    solve(u0, t=1.0, nu=0.01, dt=1e-3) -> u at time t, same grid
    pairs(seeds, n=64, fine=1024) -> (starts, ends) on n points, solved on `fine` points and
        sampled every fine / n
"""
import numpy as np

NU, T = 0.01, 1.0


def initial(seed, n=1024, modes=4):
    rng = np.random.default_rng([seed, 2626])
    x = np.arange(n) * 2 * np.pi / n
    u = np.zeros(n)
    for k in range(1, modes + 1):
        a, phase = rng.normal() / k, rng.uniform(0, 2 * np.pi)
        u += a * np.sin(k * x + phase)
    return u


def solve(u0, t=T, nu=NU, dt=1e-3):
    n = len(u0)
    k = np.fft.rfftfreq(n, 1.0 / n)
    keep = k < n / 3                                        # dealiasing, the 2/3 rule
    lin = -nu * k ** 2

    def nonlinear(v):                                       # -(u^2 / 2)_x, in Fourier space
        u = np.fft.irfft(v, n)
        return -0.5j * k * np.fft.rfft(u * u) * keep

    v = np.fft.rfft(u0)
    e, e2 = np.exp(lin * dt), np.exp(lin * dt / 2)
    for _ in range(round(t / dt)):                          # RK4 with an integrating factor
        a = nonlinear(v)
        b = nonlinear(e2 * (v + dt / 2 * a))
        c = nonlinear(e2 * v + dt / 2 * b)
        d = nonlinear(e * v + dt * e2 * c)
        v = e * v + dt / 6 * (e * a + 2 * e2 * (b + c) + d)
    return np.fft.irfft(v, n)


def pairs(seeds, n=64, fine=1024):
    starts, ends = [], []
    for seed in seeds:
        u0 = initial(seed, fine)
        starts.append(u0[:: fine // n])
        ends.append(solve(u0)[:: fine // n])
    return np.array(starts), np.array(ends)
