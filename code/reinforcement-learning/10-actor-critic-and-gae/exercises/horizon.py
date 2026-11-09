"""Exercise 2: after how many steps does the weight (gamma lambda)^k fall to 1/e?"""
import math

for gamma, lam in ((0.99, 0.9), (0.99, 0.95), (0.99, 0.99), (0.99, 1.0), (0.9, 0.95)):
    x = gamma * lam
    exact, rule = -1 / math.log(x), 1 / (1 - x)
    print(f"gamma {gamma}, lambda {lam}: exact {exact:6.1f} steps, rule 1/(1 - gamma lambda) {rule:6.1f}")
