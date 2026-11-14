"""Exercise 4: why pairing halves the items. The correlation of A's and B's scores on a task."""
import numpy as np
from _population import pairs

p = pairs()
va, vb = p[:, 0].var(), p[:, 1].var()
cov = np.mean((p[:, 0] - p[:, 0].mean()) * (p[:, 1] - p[:, 1].mean()))
print(f"var A {va:.4f}  var B {vb:.4f}  cov {cov:.4f}  correlation {cov / np.sqrt(va * vb):.3f}")
paired, unpaired = va + vb - 2 * cov, va + vb
print(f"variance of a task's difference: paired {paired:.4f}  unpaired {unpaired:.4f}  "
      f"ratio {unpaired / paired:.3f}")
