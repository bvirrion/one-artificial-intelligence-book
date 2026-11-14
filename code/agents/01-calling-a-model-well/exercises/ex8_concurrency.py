"""Exercise 8: a model of s12. Each call waits L seconds on the network and computes c seconds on the one core; W
workers overlap the waits but not the computing. Throughput = min(W / (L + c), 1 / c)."""
L = 0.020
for c in (0.0067, 0.0080):
    row = [f"{min(w / (L + c), 1 / c):6.1f}" for w in (1, 2, 4, 8)]
    print(f"c = {1000 * c:.1f} ms: predicted a second for 1, 2, 4, 8 workers: {' '.join(row)}")
print("a hosted model: R requests a second allowed, latency T seconds -> workers needed W = R * T")
for r, t in ((10, 1.5), (10, 4.0), (50, 1.5)):
    print(f"  R = {r}/s, T = {t} s: W = {r * t:.0f}")
