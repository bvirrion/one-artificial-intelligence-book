"""Three flips, three heads: what is the bias?"""
heads, n = 3, 3
print("maximum likelihood, h / n:", heads / n)
print("posterior mean under Beta(1, 1), (h + 1) / (n + 2):", (heads + 1) / (n + 2))
