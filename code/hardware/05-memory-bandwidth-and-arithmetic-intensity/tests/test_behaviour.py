"""What chapter 5's code claims on any machine: the laptop's roof is read from the captured outputs,
the intensities by formula match the printed ones, the published roofs give the printed ridges, and
the weekend problem's reading of s08 classifies the kernels as the text does."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.roofline import Roof, intensity  # noqa: E402
from laptop_roof import laptop_roof  # noqa: E402


def test_laptop_roof_matches_outputs():
    roof = laptop_roof()
    stream = (HERE / "outputs/s02_stream.txt").read_text()
    peak = (HERE / "outputs/s04_peak.txt").read_text()
    assert f"{roof.bandwidth / 1e9:.1f} GB/s" in stream.splitlines()[4]
    assert f"{roof.peak_flops / 1e9:.1f} GFLOP/s" in peak.splitlines()[5]
    assert 3 < roof.ridge() < 12  # a laptop core: a few FLOPs a byte


def test_formulas():
    assert intensity(2 * 1024**3, 12 * 1024**2) == 1024 / 6
    assert abs(Roof(312e12, 1555e9).ridge() - 200.64) < 0.01
    assert abs(Roof(275e12, 1200e9).ridge() - 229.17) < 0.01


def test_weekend_reading():
    out = subprocess.run([sys.executable, "exercises/pb_roofline.py"], cwd=HERE, capture_output=True,
                         text=True, check=True).stdout
    assert "cache triad, in L2" in out and "DRAM  LayerNorm" in out and "cache matmul 1024" in out
    assert "DRAM  matmul 2048" in out and "largest error from DRAM:" in out
