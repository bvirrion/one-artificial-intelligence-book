"""Exercise 4: majority votes of independent and of correlated voters, each right with probability p."""
from math import comb


def majority(p, voters):
    return sum(comb(voters, k) * p**k * (1 - p) ** (voters - k) for k in range(voters // 2 + 1, voters + 1))


def correlated(p, voters, share):
    """With probability `share` every voter copies one shared vote; otherwise they vote independently."""
    return share * p + (1 - share) * majority(p, voters)


def main():
    out = {}
    for voters in (1, 11, 101, 1001):
        out[voters] = (majority(0.6, voters), correlated(0.6, voters, 0.3))
    return out


if __name__ == "__main__":
    for voters, (a, b) in main().items():
        print(f"{voters:5d} voters: independent {a:.4f}, correlated {b:.4f}")
