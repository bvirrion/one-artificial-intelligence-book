"""Narayanan et al. 2021's Table 1 against their own formulas: parameters from equation (2),
each run's FLOP/s against the A100's 312 TFLOP/s and the GPU count, the seconds of one
iteration from equation (3), and their two end-to-end training times. Published figures."""
from lab.perfmodel import megatron_flops, megatron_params, training_seconds

V, S, PEAK, DAY = 51200, 2048, 312e12, 86400
TABLE_1 = [  # billions, heads, h, layers, t, p, GPUs, batch, TFLOP/s a GPU, % of peak, PFLOP/s
    (1.7, 24, 2304, 24, 1, 1, 32, 512, 137, 44, 4.4),
    (18.4, 48, 6144, 40, 8, 1, 256, 1024, 135, 43, 34.6),
    (145.6, 96, 12288, 80, 8, 8, 1536, 2304, 148, 47, 227.1),
    (1008.0, 160, 25600, 128, 8, 64, 3072, 3072, 163, 52, 502.0)]
print("billions: paper eq.(2) | % of peak: paper ours | PFLOP/s: paper ours | s/iteration")
for P, _, h, layers, _, _, n, B, X, pct, agg in TABLE_1:
    F = megatron_flops(B, S, layers, h, V)
    ours = megatron_params(layers, h, V, S) / 1e9
    print(f"{P:7.1f} {ours:7.1f} | {pct:3} {X * 1e12 / PEAK:6.1%}"
          f" | {agg:6.1f} {n * X / 1e3:6.1f} | {F / (n * X * 1e12):6.1f}")
print(f"175B, 300B tokens, 1024 GPUs at 140 TFLOP/s: "
      f"{training_seconds(300e9, 175e9, 1024, 140e12) / DAY:.1f} days (paper: 34)")
print(f"1T, 450B tokens, 3072 GPUs at 163 TFLOP/s: "
      f"{training_seconds(450e9, 1008e9, 3072, 163e12) / DAY:.1f} days (paper: 84)")
K, B, d = 64, 3072, 3072 // (8 * 64)  # 1T: pipeline 64, batch 3072, data-parallel 6
M = B // d  # microbatches per pipeline, if each holds one sequence (assumed)
print(f"1T bubble, microbatches of one sequence: M = {M}, (K-1)/M = {(K - 1) / M:.1%}")
