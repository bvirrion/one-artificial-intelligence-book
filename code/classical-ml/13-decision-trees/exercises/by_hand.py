"""Exercise 1: impurities and gains of small counts, to check a hand computation."""
from s01_impurity import entropy, gini


def main():
    parent, left, right = [6, 2], [5, 0], [1, 2]
    gini_gain = gini(parent) - (5 * gini(left) + 3 * gini(right)) / 8
    info_gain = entropy(parent) - (5 * entropy(left) + 3 * entropy(right)) / 8
    return gini(parent), entropy(parent), gini([3, 3, 2]), entropy([3, 3, 2]), gini_gain, info_gain


if __name__ == "__main__":
    print("Gini [6,2] {:.4f} entropy {:.4f}; Gini [3,3,2] {:.4f} entropy {:.4f}; gains {:.4f} {:.4f}".format(*main()))
