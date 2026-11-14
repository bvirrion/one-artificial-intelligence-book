"""Exercise 6: a planned run of 20 000 H100 for 90 days at 40 % utilisation. When does its
cumulative compute pass 10^25, and why do the guidelines expect the estimate before the run?"""
GPUS, DAYS, PEAK, U = 20_000, 90, 989e12, 0.40
rate = GPUS * PEAK * U
total = rate * DAYS * 86400
print(f"planned compute {total:.2e} FLOP, {total / 1e25:.1f}x the presumption")
print(f"passes 10^25 on day {1e25 / rate / 86400:.1f} of {DAYS}")
for share in (0.10, 0.25):
    print(f"a {share:.0%} smaller cluster passes it on day {1e25 / (rate * (1 - share)) / 86400:.1f}")
