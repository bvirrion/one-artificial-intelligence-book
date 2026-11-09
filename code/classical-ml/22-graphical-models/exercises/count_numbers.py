"""Exercise 2: numbers needed by a full joint table and by a network of binary nodes with at most k parents."""


def main(n=10, k=2):
    joint = 2**n - 1  # every row but one; the last is 1 minus the rest
    network = n * 2**k  # one number per row of each node's table, at worst
    sprinkler = 1 + 1 + 4 + 2
    return joint, network, 2**4 - 1, sprinkler


if __name__ == "__main__":
    print(main())
