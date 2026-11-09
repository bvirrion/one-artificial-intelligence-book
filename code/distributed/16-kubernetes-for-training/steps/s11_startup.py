"""A new file, simulated: a gang starts when its slowest pod has pulled its image and started."""
import numpy as np

rng = np.random.default_rng(0)
print("simulated: each pod's start lognormal, median 40 s, sigma 0.5; 2,000 gangs of each size")
print(f"{'pods':>6} {'median start':>13} {'99th percentile':>16}")
for pods in (1, 8, 64, 512, 4096):
    gang = (40 * np.exp(0.5 * rng.standard_normal((2000, pods)))).max(axis=1)  # all must be up before step 0
    print(f"{pods:>6} {np.median(gang):>12.0f}s {np.quantile(gang, 0.99):>15.0f}s")
