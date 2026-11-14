from search import final, pool

settings = pool(method=False)
best, at = 0.0, {}
for i, c in enumerate(settings, 1):
    best = max(best, final(c))
    at[i] = best
print(f"{'settings':>8}{'epochs':>8}{'best so far':>13}")
for n in (1, 3, 9, 27, 81, 200):
    print(f"{n:>8}{27 * n:>8}{100 * at[n]:>13.2f}")
first = min(n for n in at if at[n] == at[200])
print(f"the best of 200 first found at setting {first}")
