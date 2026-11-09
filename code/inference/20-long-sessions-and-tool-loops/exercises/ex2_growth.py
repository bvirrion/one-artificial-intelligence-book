"""Exercise 2: a session of n turns, system prompt S, g tokens added a turn: the input tokens prefilled without a
cache, n S + g n(n-1)/2, against with one, S + g (n-1); their ratio grows with n."""
S, G = 3000, 865
print("turns   without a cache   with one   ratio")
for n in (5, 10, 20, 40, 80):
    without, with_cache = n * S + G * n * (n - 1) / 2, S + G * (n - 1)
    print(f"{n:5} {without:17,.0f} {with_cache:10,.0f} {without / with_cache:7.1f}")
