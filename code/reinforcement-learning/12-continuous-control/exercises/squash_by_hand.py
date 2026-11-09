"""Exercise 3: log pi(a) for u = 0.5 under Normal(0, 1), squashed by tanh, piece by piece."""
import math

u = 0.5
log_mu = -0.5 * u**2 - 0.5 * math.log(2 * math.pi)
correction = math.log(1 - math.tanh(u) ** 2)
print(f"a = tanh(u) = {math.tanh(u):.4f}")
print(f"log mu(u) = {log_mu:.4f}; log(1 - tanh^2 u) = {correction:.4f}; log pi(a) = {log_mu - correction:.4f}")
