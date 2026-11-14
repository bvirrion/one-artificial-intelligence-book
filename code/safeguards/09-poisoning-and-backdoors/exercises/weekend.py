"""Weekend problem: the audit bound. Reading m of N examples at random misses all k poisons with probability
C(N-k, m) / C(N, m) <= (1 - k/N)^m <= exp(-m k / N); for 95 % confidence of seeing one, m = N ln 20 / k, about 3N/k."""
import math


def reads(n, k, miss=0.05):
    """The smallest m with C(n-k, m) / C(n, m) <= miss, the product of (n-k-i) / (n-i) for i < m."""
    p, m = 1.0, 0
    while p > miss:
        p *= (n - k - m) / (n - m)
        m += 1
    return m


print(f"ln 20 = {math.log(20):.4f}")
print("     N    k   exact m   N ln20 / k   3N/k")
for n in (1000, 3000, 9000):
    for k in (1, 10, 50):
        m = reads(n, k)
        print(f"{n:>6} {k:>4} {m:>9} {n * math.log(20) / k:>12.1f} {3 * n / k:>6.0f}")
