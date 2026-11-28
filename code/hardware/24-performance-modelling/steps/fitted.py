"""The laptop with the share of peak and the cost per call that s04 fitted, read from its
captured output, so that the model steps after it start from one measured machine."""
import re
from pathlib import Path

from laptop import laptop

S04 = Path(__file__).resolve().parents[1] / "outputs" / "s04_fitted_on_test.txt"


def fitted():
    text = S04.read_text()
    u = float(re.search(r"utilisation ([\d.]+)", text).group(1))
    us = float(re.search(r"cost per call ([\d.]+) us", text).group(1))
    return laptop(utilisation=u, op_overhead=us * 1e-6)
