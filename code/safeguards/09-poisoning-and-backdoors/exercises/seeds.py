"""Exercise 1: the backdoor rate of each of the three guards behind s03's n = 3,000 column."""
import lab.poisoning as po

for count in (1, 2, 5, 10, 20):
    rates = [po.backdoor_rate(*po.poisoned(3000, count, seed=s))[0] for s in (1, 2, 3)]
    print(f"{count:>3} poisons: code given {rates} of 50, by seed")
