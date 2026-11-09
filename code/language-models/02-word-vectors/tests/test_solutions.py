"""Every numerical answer in the solutions file, recomputed."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]

ROWS = {"plural": (132, 129, 1, 0, 2, 0, 109, 111), "past": (132, 109, 21, 0, 2, 0, 11, 0), "adjective": (132, 117, 11, 0, 0, 4, 0, 11),
        "symbol": (110, 24, 51, 0, 20, 15, 31, 0), "unit": (90, 60, 18, 0, 1, 11, 7, 0)}


def test_exercises():
    assert round(math.log(8 * 10000 / (100 * 200)), 3) == 1.386 and round(math.log(0.5), 3) == -0.693
    assert round((1e-3 / 0.08859) ** 0.5, 3) == 0.106 and round((1e-5 / 0.08859) ** 0.5, 4) == 0.0106
    assert 2 * 10_000 * 100 == 2_000_000 and 4 * 2_000_000 == 8_000_000


def test_audit_table():
    for n, b, a2, a, right, other, _, _ in ROWS.values():
        assert b + a2 + a + right + other == n
    total = sum(r[0] for r in ROWS.values())
    assert total == 596
    assert round(sum(r[1] for r in ROWS.values()) / total, 3) == 0.737
    assert round(sum(r[2] for r in ROWS.values()) / total, 3) == 0.171
    margins = {k: round((r[6] - r[7]) / r[0], 3) for k, r in ROWS.items()}
    assert margins == {"plural": -0.015, "past": 0.083, "adjective": -0.083, "symbol": 0.282, "unit": 0.078}
    assert round(sum(margins.values()) / 5, 3) == 0.069
    assert sum(r[6] for r in ROWS.values()) == 158 and sum(r[7] for r in ROWS.values()) == 122
    assert round(36 / 596, 3) == 0.060
    assert round((0.826 * 0.174 / 132) ** 0.5, 3) == 0.033 and round((0.282 * 0.718 / 110) ** 0.5, 3) == 0.043
    assert round(20 / 31, 3) == 0.645
    assert round((0.318 + 0.318 + 0.273) / 3, 3) == 0.303


@pytest.mark.reference
def test_reference_scripts():
    out = subprocess.run([sys.executable, str(HERE / "exercises/offset_audit.py")], capture_output=True, text=True, check=True).stdout
    assert "plural      132   129     1     0     2     0 |  109    111  -0.015" in out
    out = subprocess.run([sys.executable, str(HERE / "exercises/ppmi_variants.py")], capture_output=True, text=True, check=True).stdout
    assert "window 2      plural 0.689" in out and "only-b plural 0.333" in out
    assert "PMI no clip   plural 0.864" in out and "0.493" in out
    out = subprocess.run([sys.executable, str(HERE / "exercises/reversed.py")], capture_output=True, text=True, check=True).stdout
    assert "plural      reversed accuracy 0.477" in out
