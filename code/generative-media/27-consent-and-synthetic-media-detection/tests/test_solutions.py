"""Every numerical answer in the solutions file, recomputed or checked against the outputs; the
digits of exercise scripts carry the reference mark."""

import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join(
    (ROOT / "parts/generative-media/solutions/27-consent-and-synthetic-media-detection.tex")
    .read_text(encoding="utf8")
    .split()
)
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)  # term links
OUT = HERE / "outputs"
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}


def run(script):
    return subprocess.run(
        [sys.executable, str(HERE / "exercises" / script)],
        capture_output=True,
        text=True,
        env=ENV,
        timeout=3600,
        cwd=HERE / "exercises",
    ).stdout


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


def precision(recall, fpr, rate):
    return recall * rate / (recall * rate + fpr * (1 - rate))


def test_by_hand():
    assert round(0.015 * 999, 3) == 14.985 and round(100 * precision(0.99, 0.015, 1e-3), 2) == 6.20
    assert round(14.985 / 0.99, 1) == 15.1 and round(100 * 0.99 / 999, 3) == 0.099
    assert round(100 * 0.99 / (9 * 999), 3) == 0.011
    assert round(100 * (1 - 0.05 ** (1 / 200)), 2) == 1.49 and round(100 * 3 / 200, 1) == 1.5
    assert abs(math.log(20) / 1e-4 - 30_000) < 100 and (1 - 0.015) ** 200 > 0.048
    assert round(100 * precision(0.99, 0.9, 1e-3), 2) == 0.11 and round(0.9 * 999 / 0.99) == 908
    assert round(0.759 - 0.738, 3) == 0.021 and round(100 - 17.5, 1) == 82.5
    assert round(0.01 * 999_900) == 9999
    for n in ("14.985", "6.20\\,\\%", "15.1", "0.099\\,\\%", "0.011\\,\\%", "1.49\\,\\%",
              "30\\,000", "0.11\\,\\%", "908", "0.021", "82.5", "999\\,900"):
        assert n in SOL, n


def test_from_outputs():
    assert "real: 12.5% of log-mel cells at the floor" in out("s01_data")
    assert "griffin-lim  (never seen)  AUC 0.738" in out("s04_new_generator")
    assert "griffin-lim  (never seen)  AUC 0.759" in out("s06_retrain")
    base = out("s05_base_rate")
    assert "one fake in  1,000:  precision   6.20%" in base and "180 of 200 real clips" in base
    assert "one fake in  1,000:  precision   0.11%" in base
    attack = out("s07_attack")
    assert "sign  eps 0.30 x RMS (SNR  15.1 dB):  fakes flagged 100.0%" in attack
    assert "adam  eps 0.10 x RMS (SNR  46.4 dB):  fakes flagged  17.5%" in attack
    assert "codec round trip     AUC 0.527" in out("s08_laundering")
    for phrase in ("SNR $-2.3$\\,dB", "12.5\\,\\%", "0.738 becomes 0.759", "0.999; no real clip",
                   "It takes the AUC to 0.527", "180 of 200 real clips flagged"):
        assert phrase in SOL, phrase


@pytest.mark.reference
def test_exercises():
    noisy = run("noisy_real.py")
    assert "no noise                       real clips flagged as synthetic   0.0%" in noisy
    for snr in (60, 50, 40, 30):
        assert f"noise {snr} dB under the speech   real clips flagged as synthetic 100.0%" in noisy
    by_gen = run("scores_by_generator.py")
    for line in ("real         score quartiles 0.000  0.000  0.000",
                 "gan          score quartiles 1.000  1.000  1.000",
                 "codec        score quartiles 1.000  1.000  1.000",
                 "griffin-lim  score quartiles 0.000  0.000  0.001"):
        assert line in by_gen
    for n in ("0.0\\,\\%", "100.0\\,\\% at every level", "0.000, 0.000 and 0.001"):
        assert n in SOL, n
