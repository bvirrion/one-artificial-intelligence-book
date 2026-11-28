"""This laptop's roof, read from the captured outputs of s02 (STREAM's triad on arrays ten
times the L3) and s04 (ten accumulators of AVX2 fused multiply-adds): measured once, used
by the later steps."""
import re
from pathlib import Path

from lab.roofline import Roof

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"


def laptop_roof() -> Roof:
    stream = (OUTPUTS / "s02_stream.txt").read_text()
    peak = (OUTPUTS / "s04_peak.txt").read_text()
    gb_s = float(re.search(r"triad .* ([\d.]+) GB/s", stream).group(1))
    gflop_s = float(re.search(r"10 accumulator\(s\) +([\d.]+) GFLOP/s", peak).group(1))
    return Roof(gflop_s * 1e9, gb_s * 1e9, "laptop core")
