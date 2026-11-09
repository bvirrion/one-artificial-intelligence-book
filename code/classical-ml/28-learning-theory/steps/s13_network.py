import re
from pathlib import Path

import numpy as np

# Chapter 27's network: 11 inputs, two hidden layers of 128, two outputs, trained on 3000 rows.
LAYERS = [11, 128, 128, 2]
CH27 = Path(__file__).resolve().parents[2] / "27-calibration-and-uncertainty" / "outputs" / "s01_overconfident.txt"


def parameters(layers):
    return sum(a * b + b for a, b in zip(layers[:-1], layers[1:], strict=True))


def uniform_gap(log_h, m, delta):
    """Finite class, any labels: every rule's training and true error differ by at most this, w.p. 1 - delta."""
    return np.sqrt((log_h + np.log(2 / delta)) / (2 * m))


if __name__ == "__main__":
    d, m, delta = parameters(LAYERS), 3000, 0.05
    log_h = 64 * d * np.log(2)  # each parameter a 64-bit float: |H| <= 2^(64 d)
    print(f"parameters {d}; ln|H| <= {log_h:,.0f}")
    print(f"bound on the gap at m = {m}: {uniform_gap(log_h, m, delta):.1f} (an error rate never exceeds 1)")
    need = int(np.ceil((log_h + np.log(2 / delta)) / (2 * 0.1**2)))
    print(f"rows for a gap below 0.1: {need:,}")
    acc = [float(v) for v in re.findall(r"accuracy (\d\.\d+)", CH27.read_text(encoding="utf8"))]
    print(f"measured in chapter 27: training error {1 - acc[0]:.3f}, test error {1 - acc[1]:.3f}, "
          f"gap {acc[0] - acc[1]:.3f}")
