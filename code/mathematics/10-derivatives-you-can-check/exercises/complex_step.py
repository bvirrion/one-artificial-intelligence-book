"""Exercise 6: a nudge in the imaginary direction."""
import cmath
import math


def f(z):
    return cmath.sin(z) * cmath.exp(z)


def df(x):
    return math.cos(x) * math.exp(x) + math.sin(x) * math.exp(x)


x = 0.7
print(f"{'h':>7}{'central error':>15}{'complex-step error':>20}")
for h in (1e-4, 1e-6, 1e-8, 1e-20, 1e-100):
    central = ((f(x + h) - f(x - h)) / (2 * h)).real
    step = f(complex(x, h)).imag / h
    print(f"{h:7.0e}{abs(central - df(x)):15.2e}{abs(step - df(x)):20.2e}")
