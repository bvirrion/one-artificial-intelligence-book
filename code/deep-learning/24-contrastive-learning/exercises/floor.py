"""Exercise 2: the lowest InfoNCE can go at each temperature, for a batch of N = 128 images."""
import math

if __name__ == "__main__":
    n = 128
    lowest_mean = -1 / (n - 1)  # the strangers' cosines cannot average below this
    print("temperature   floor of the loss   partner's softmax share at the floor")
    for t in (0.05, 0.2, 1.0, 5.0):
        floor = math.log(1 + (2 * n - 2) * math.exp((lowest_mean - 1) / t))
        print(f"{t:11}   {floor:17.4f}   {math.exp(-floor):36.4f}")
