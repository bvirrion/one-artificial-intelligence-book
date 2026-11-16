"""Exercise 8: bits per value of a frame, a difference, and a motion-compensated residual."""
import numpy as np
from _steps import load

e = load("s04_entropy")
m = load("s06_compensate")
q = np.round(m.video * 255).astype(np.int16)
alone = np.mean([e.entropy(f) for f in q])
diff = np.mean([e.entropy(q[t] - q[t - 1]) for t in range(1, len(q))])
fields = [m.block_match(q[t - 1], q[t]) for t in range(1, len(q))]
resid = np.mean([e.entropy(q[t] - m.compensate(q[t - 1], fields[t - 1])) for t in range(1, len(q))])
vec = e.entropy(np.concatenate([f.reshape(-1, 2) @ np.array([16, 1]) for f in fields]))
n, blocks = q[0].size, fields[0].shape[0] * fields[0].shape[1]
print(f"bits per value: frame {alone:.3f}, difference {diff:.3f}, residual {resid:.3f}")
print(f"bits per vector: {vec:.3f} ({blocks} vectors a frame)")
p = len(q) - 1
print(f"P-frames, differences: {p * n * diff:.0f} bits; residuals and vectors: "
      f"{p * (n * resid + blocks * vec):.0f} bits")
