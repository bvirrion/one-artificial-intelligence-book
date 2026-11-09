"""Exercise 2: two splits that misclassification error cannot tell apart, and Gini and entropy can."""
from s01_impurity import entropy, gini


def error(counts):
    return 1 - max(counts) / sum(counts)


def after(impurity, children):
    n = sum(sum(c) for c in children)
    return sum(sum(c) / n * impurity(c) for c in children)


def main():
    a, b = ([300, 100], [100, 300]), ([200, 400], [200, 0])
    return {name: (after(f, a), after(f, b)) for name, f in (("error", error), ("gini", gini), ("entropy", entropy))}


if __name__ == "__main__":
    for name, (x, y) in main().items():
        print(f"{name:8s} after A {x:.4f}  after B {y:.4f}")
