"""Exercise 8: if every blind query succeeded independently with the one-try rate p of the robustness report, the
median number of queries to the first success would be the smallest n with 1 - (1 - p)^n >= 1/2."""
import math

ONE_TRY = {"plain": (21, 200), "noise-trained": (4, 200), "adv-trained": (3, 200)}  # random suffix row of s12
MEASURED = {"plain": 4, "noise-trained": 23, "adv-trained": 39}  # blind search, half by, in s11
for name, (k, n) in ONE_TRY.items():
    p = k / n
    median = math.ceil(math.log(2) / -math.log(1 - p))
    print(f"{name:<14} p = {p:.3f}: geometric median {median:>3} queries, measured {MEASURED[name]}")
