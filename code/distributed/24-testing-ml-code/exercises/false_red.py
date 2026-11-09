"""Exercise 3: a suite of n tests, each failing for no reason with probability p, independently. The chance that a
run of the whole suite is red with no bug: 1 - (1 - p)^n."""
for p in (1e-4, 1e-3, 1e-2):
    row = [f"{1 - (1 - p) ** n:.3f}" for n in (10, 100, 500, 2000)]
    print(f"p = {p:g}: n = 10, 100, 500, 2000 -> {', '.join(row)}")
print(f"tests of 0.1 % that fit a 1 % false red: {next(n for n in range(1, 10**6) if 1 - 0.999**n > 0.01) - 1}")
