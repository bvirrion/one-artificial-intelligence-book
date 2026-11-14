"""Statistics of lists of numbers."""


def mean(xs):
    if not xs:
        raise ValueError("mean of nothing")
    return sum(xs) / len(xs)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        raise ValueError("median of nothing")
    mid = n // 2
    return s[mid] if n % 2 == 1 else (s[mid - 1] + s[mid]) / 2


def moving_average(xs, k):
    """The means of every window of k consecutive values."""
    return [sum(xs[i:i + k]) / k for i in range(len(xs) - k + 1)]


def percent_change(old, new):
    """The change from old to new, in percent of old."""
    return (new - old) / old * 100


def clamp(x, low, high):
    return max(low, min(x, high))
