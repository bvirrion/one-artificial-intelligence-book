"""Every numerical answer in the solutions file, recomputed. Scripts that load a model are
`reference`."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/14-multilingual-and-multimodal-evals.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_exercises():
    assert round(95682 / 38330, 2) == 2.50 and round(95171 / 95682, 3) == 0.995
    assert round(3192 / 2652, 3) == 1.204 and round(3.405 / 3.273, 3) == 1.040
    assert round(44988 / 38903, 3) == 1.156 and round(1.040 * 1.156, 3) == 1.202
    assert round(0.643 * 600) == 386 and round(0.498 * 600) == 299
    assert round(87 / 386, 3) == 0.225
    assert "22.5\\% of what French earned" in SOL


def test_problem_arithmetic():
    assert round((0.622 - 0.410) / 0.622, 2) == 0.34
    assert round(1 - 0.592 - 0.117, 3) == 0.291
    assert round(0.333 - 0.022, 3) == 0.311
    assert [round((0.978 - s) * 100, 1) for s in (0.395, 0.667, 0.812, 0.847, 0.890, 0.910)] == [
        58.3, 31.1, 16.6, 13.1, 8.8, 6.8]
    assert round(44.7 - 3.6) == 41


def test_reader_script():
    out = run("train_reader.py")
    for line in ("25 0.395 [0.356, 0.434] 0.617 0.007", "50 0.667 [0.629, 0.704] 0.330 0.018",
                 "100 0.812", "200 0.847", "400 0.890", "797 0.910 [0.887, 0.933] 0.070 0.020"):
        assert line in out, line


@pytest.mark.reference
def test_model_scripts():
    out = run("noun_tokens.py")
    assert "en 2.95 0.400" in out and "es 4.00 0.050" in out
    assert "correlation across the six languages: -0.75" in out
    out = run("normalise.py")
    for line in ("fr 0.808 0.808 œuf: œ -> á x11, île: î -> é x8, année: a -> an x4",
                 "es 0.883 0.883 isla: i -> s x8, leche: l -> s x6",
                 "pt 0.792 0.792 ilha: i -> e x8, dia: d -> p x7, leite: l -> s x6, "
                 "ano: a -> an x4"):
        assert line in out, line
    out = run("clustered.py")
    assert "en 0.388 [0.326, 0.449] 0.388 [0.189, 0.586] 3.21" in out
    assert "es 0.042 [0.016, 0.067] 0.042 [-0.031, 0.114] 2.87" in out
    assert "id 0.067 [0.035, 0.098] 0.067 [-0.006, 0.140] 2.30" in out
    out = run("english_only.py")
    for line in ("en 0.778", "fr 0.235", "nl 0.387 0.00 0.70", "pt 0.213",
                 "id 0.262 0.00 0.00 0.00 0.86 0.45"):
        assert line in out, line
