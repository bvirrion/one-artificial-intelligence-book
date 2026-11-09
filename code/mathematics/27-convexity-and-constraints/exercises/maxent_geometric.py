import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

m, n = 2.0, 200
k = np.arange(n)
q = 1 / (1 + m)
geometric = q * (1 - q) ** k
print(f"geometric with p = 1/(1 + m) = {q:.4f}: mean {geometric @ k:.4f}, first terms {np.round(geometric[:5], 4)}")
entropy = -(geometric * np.log(geometric)).sum()
print(f"entropy {entropy:.4f} nats; formula (1 + m) ln(1 + m) - m ln m = {(1 + m) * np.log(1 + m) - m * np.log(m):.4f}")
cut = 40
result = minimize(lambda p: np.sum(p * np.log(np.maximum(p, 1e-300))), np.full(cut, 1 / cut), bounds=[(0, 1)] * cut,
                  constraints=[{"type": "eq", "fun": lambda p: p.sum() - 1},
                               {"type": "eq", "fun": lambda p: p @ np.arange(cut) - m}], options={"ftol": 1e-14,
                                                                                                  "maxiter": 1_000})
print(f"scipy on 0..{cut - 1}: first terms {np.round(result.x[:5], 4)}, entropy {-result.fun:.4f}")
