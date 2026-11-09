"""The share of the cube [-1, 1]^d inside the unit ball, and what hit-or-miss sampling can do with it."""
import math

if __name__ == "__main__":
    print("  d   share of the cube   samples for 10% relative error")
    for d in (2, 5, 10, 20, 50):
        share = math.pi ** (d / 2) / math.gamma(d / 2 + 1) / 2 ** d
        print(f"{d:>3}   {share:>17.3e}   {(1 - share) / (share * 0.01):>12.3e}")
