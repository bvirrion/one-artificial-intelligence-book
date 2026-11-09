"""Exercise: the two multipliers of a rate on the bowl with curvatures 1 and 10."""
for rate in (0.05, 0.1, 0.15, 0.18, 0.2, 0.21):
    m = (1 - rate, 1 - 10 * rate)
    fate = "diverges" if max(abs(v) for v in m) > 1 else "stalls" if max(abs(v) for v in m) == 1 else "converges"
    print(f"rate {rate:4.2f}: multipliers {m[0]:+.2f} and {m[1]:+.2f}   {fate}, slowest {max(abs(v) for v in m):.2f}")
