import numpy as np

steady = [40.0] * 100                    # ms between tokens
stalls = ([25.0] * 24 + [400.0]) * 4     # mostly faster, with a pause every 25 tokens

for name, gaps in (("steady", steady), ("stalls", stalls)):
    gaps = np.array(gaps)
    print(f"{name}: {len(gaps)} gaps, total {gaps.sum():.0f} ms, mean {gaps.mean():.1f} ms, "
          f"p50 {np.percentile(gaps, 50):.1f}, p99 {np.percentile(gaps, 99):.1f}, max {gaps.max():.1f}")
