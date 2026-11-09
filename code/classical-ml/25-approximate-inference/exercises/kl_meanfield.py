"""Exercise 3: the mean-field KL at the optimum, -log(1 - rho^2) / 2, and the rho that costs one nat."""
import numpy as np


def main():
    kls = {rho: round(-0.5 * np.log(1 - rho**2), 3) for rho in (0.5, 0.9, 0.99)}
    rho_one_nat = round(np.sqrt(1 - np.exp(-2.0)), 4)
    return kls, rho_one_nat, round(np.sqrt(1 - rho_one_nat**2), 4)


if __name__ == "__main__":
    print(main())
