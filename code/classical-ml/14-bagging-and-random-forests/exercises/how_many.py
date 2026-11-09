"""Exercise 2: members needed to come within ten percent of the correlation floor."""
import math


def needed(rho, within=0.1):
    """Smallest B with (1 - rho) / B <= within * rho."""
    return math.ceil((1 - rho) / (within * rho) - 1e-12)


def main():
    return {rho: needed(rho) for rho in (0.02, 0.1, 0.3, 0.7)}


if __name__ == "__main__":
    print(main())
