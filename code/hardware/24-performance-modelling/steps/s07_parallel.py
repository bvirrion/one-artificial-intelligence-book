"""The terms tensor and pipeline parallelism add, for one layer of the 175-billion-parameter
GPT shape (h 12288, s 2048) on an invented part: 300 TFLOP/s at half its peak, links of
450 GB/s inside a server and 50 GB/s between servers, as chapter 22's cluster had."""
from lab.perfmodel import bubble_fraction, ring_all_reduce

h, s, b = 12288, 2048, 1  # hidden size, sequence, microbatch
PEAK, U, ALPHA = 300e12, 0.5, 5e-6  # FLOP/s, share of peak, seconds a step (assumed)
layer_flops = 96 * b * s * h**2 * (1 + s / (6 * h))  # a layer: forward twice, backward
print("tensor-parallel layer:  compute    all-reduces  comm/compute")
for t, link, where in ((2, 450e9, "in a server"), (8, 450e9, "in a server"),
                       (8, 50e9, "across servers")):
    compute = layer_flops / t / (PEAK * U)
    comm = 4 * ring_all_reduce(2 * b * s * h, t, ALPHA, link)  # 2 forward, 2 backward, bf16
    print(f"t = {t}, {where:15} {compute * 1e3:6.2f} ms {comm * 1e3:9.2f} ms"
          f"{comm / compute:11.1%}")

print("pipeline of K stages, M microbatches: idle share (K-1)/(M+K-1), Narayanan's (K-1)/M")
for K, M in ((8, 8), (8, 32), (8, 128), (64, 512)):
    print(f"K = {K:2}, M = {M:3}: {bubble_fraction(K, M):6.1%} {(K - 1) / M:8.1%}")
