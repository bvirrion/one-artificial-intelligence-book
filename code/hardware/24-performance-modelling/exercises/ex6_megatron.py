"""Exercise 24.6: the other rows of Narayanan et al.'s Table 1 through the same formulas:
parameters, share of the A100's peak, seconds of one iteration. Published figures."""
from lab.perfmodel import megatron_flops, megatron_params

V, S, PEAK = 51200, 2048, 312e12
ROWS = [(3.6, 3072, 30, 64, 512, 138, 44), (7.5, 4096, 36, 128, 512, 142, 46),
        (39.1, 8192, 48, 512, 1536, 138, 44), (76.1, 10240, 60, 1024, 1792, 140, 45),
        (310.1, 16384, 96, 1920, 2160, 155, 50), (529.6, 20480, 105, 2520, 2520, 163, 52)]
for P, h, layers, n, B, X, pct in ROWS:
    F = megatron_flops(B, S, layers, h, V)
    print(f"{P:6.1f}B: eq.(2) {megatron_params(layers, h, V, S) / 1e9:6.1f}; {pct}% vs "
          f"{X * 1e12 / PEAK:5.1%}; {F / (n * X * 1e12):6.1f} s an iteration")
