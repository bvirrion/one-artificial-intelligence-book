"""What chapter 7's code claims on any machine: the acceptance verdicts follow the floor, fused
AdamW is bit-identical, SDPA differs only by rounding, the mask-free model reads the future, and
the report and the problem's numbers follow from the captured outputs alone."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from acceptance import FLOOR, verdict  # noqa: E402
from project import Setup, losses  # noqa: E402
from s06_attention import FusedAttention, with_attention  # noqa: E402


class NoMask(FusedAttention):
    causal = False


def captured(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").splitlines()[1:]


def run(path):
    return subprocess.run([sys.executable, path], cwd=HERE, capture_output=True, text=True,
                          check=True).stdout.splitlines()


def test_verdicts_follow_the_floor():
    assert 0 < FLOOR < 0.1
    assert verdict(0.90, 1 - FLOOR - 1e-6) == "lower"
    assert verdict(0.90, 1 - FLOOR + 1e-6) == "no difference shown"
    assert verdict(1 + FLOOR + 1e-6, 1.2) == "higher"


def test_loss_equality_classes():
    base = losses(Setup(), steps=20)
    assert losses(Setup(adamw={"fused": True}), steps=20) == base
    sdpa = losses(with_attention(FusedAttention), steps=20)
    assert max(abs(a - b) for a, b in zip(base, sdpa, strict=True)) < 1e-5
    leak = losses(with_attention(NoMask), steps=20)
    assert max(abs(a - b) for a, b in zip(base, leak, strict=True)) > 1e-3


def test_causality_check():
    rows = run("exercises/ex2_causality.py")
    assert rows[0].endswith("0.00e+00: causal") and rows[1].endswith("0.00e+00: causal")
    assert rows[2].endswith("READS THE FUTURE")


def test_report_from_captured_outputs():
    assert run("steps/s12_report.py") == captured("s12_report")
    report = run("exercises/pb_speed_report.py")
    assert sum(line.startswith("kept:") for line in report) == 3
    assert sum(line.startswith("rejected:") for line in report) == 5
