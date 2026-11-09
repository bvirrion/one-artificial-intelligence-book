"""Exercise 7: the DARTS step with a delay of 2, which one convolution can reach alone."""
from pathlib import Path

source = (Path(__file__).resolve().parents[1] / "steps" / "s11_darts.py").read_text(encoding="utf8")
exec(source.replace("V, T, D, DELAY = 16, 32, 32, 4", "V, T, D, DELAY = 16, 32, 32, 2"))
