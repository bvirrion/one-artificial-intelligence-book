"""Exercise 2: where uniform draws land on a linear and on a log scale."""
import numpy as np

LOW, HIGH, BELOW = 0.1, 10**2.5, 3.0


def shares():
    linear = (BELOW - LOW) / (HIGH - LOW)
    log = np.log(BELOW / LOW) / np.log(HIGH / LOW)
    return round(float(linear), 4), round(float(log), 3), round(float((1 - linear) ** 40), 3)


if __name__ == "__main__":
    linear, log, none = shares()
    print(f"min_child_weight below {BELOW}: linear {linear}, log {log}; 40 linear draws with none below: {none}")
