"""Exercise 3: the smallest two-sided p-value of a paired sign-flip test with n seeds, and the
seeds needed to go below 0.05 alone, and below 0.05 / 7 for seven fixes under Holm."""
for n in range(3, 11):
    p = 2 / 2 ** n
    print(f"{n:2d} seeds: smallest p {p:.4f}; below 0.05: {p < 0.05};"
          f" below 0.05/7: {p < 0.05 / 7}")
