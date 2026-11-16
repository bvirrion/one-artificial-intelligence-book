"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex")
                      .read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("forces on molecule~0's atoms sum to $1.8\\times10^{-7}$", "s01_energy",
     "energy -10.232; forces summed over its atoms 1.8e-07"),
    ("spread by 1.51 around $-11.33$", "s01_energy", "energy mean -11.33, spread 1.51"),
    ("its error of 0.672 is about half of the mean's 1.221", "s02_mlp",
     "test error 0.672; always the mean 1.221"),
    ("get an error of 0.693", "s02_mlp", "turned 90 degrees: test error 0.693"),
    ("move by 0.435 on average, while the true energies move by $2.5\\times10^{-6}$", "s02_mlp",
     "differ by 0.435 on average, the true ones by 2.5e-06"),
    ("The true energy passes with $6.7\\times10^{-6}$ and the true forces with "
     "$2.1\\times10^{-5}$", "s03_tests",
     "true energy, invariance gap 6.7e-06 true forces, equivariance gap 2.1e-05"),
    ("The MLP's energy fails by 18.4", "s03_tests", "MLP energy, invariance gap 18.4"),
    ("fail by 1.5 on forces", "s03_tests", "MLP forces, equivariance gap 1.5"),
    ("from 1.269, worse than the mean, to 0.686, and the change under rotation from 0.925 to "
     "0.204", "s04_augment",
     "1,000 conformers, as generated : test error 1.269, change under rotation 0.925"),
    ("at 10\\,000 from 0.672 to 0.588 and from 0.456 to 0.158", "s04_augment",
     "10,000 conformers, rotated copies: test error 0.588, change under rotation 0.158"),
    ("the distance network's error is 0.040", "s05_distance",
     "distances, 1,000 : test error 0.040, invariance gap 4.3e-06"),
    ("Its invariance gap is $4.3\\times10^{-6}$", "s05_distance", "invariance gap 4.3e-06"),
    ("The MLPs fail it by 24 and 18", "s05_distance",
     "invariance gap 2.4e+01 MLP rotated copies, 10,000 : test error 0.588, invariance gap 1.8e+01"),
    ("are off by 0.133 per atom on forces of typical size 1.877", "s06_forces",
     "distances : force error 0.133 of 1.877 per atom, equivariance gap 1.1e-05"),
    ("The MLP's forces are off by 1.474", "s06_forces",
     "MLP, rotated copies : force error 1.474 of 1.877 per atom, equivariance gap 1.5e+00"),
    ("pass the equivariance test with $9.5\\times10^{-7}$ and its energy the invariance test "
     "with $4.8\\times10^{-7}$; trained, with $1.4\\times10^{-6}$ and $2.9\\times10^{-6}$",
     "s07_egnn", "untrained: updated positions, equivariance gap 9.5e-07; energy, invariance gap "
     "4.8e-07 trained : updated positions, equivariance gap 1.4e-06; energy, invariance gap 2.9e-06"),
    ("Its test error after 1\\,000 conformers is 0.255", "s07_egnn",
     "test error after 1,000 conformers 0.255"),
    ("from 1.234 to 0.686 to 0.588", "s08_curves",
     "MLP, rotated copies : test error at 100, 1,000, 10,000: 1.234, 0.686, 0.588"),
    ("starts at 0.233 with only 100 conformers", "s08_curves",
     "distances : test error at 100, 1,000, 10,000: 0.233, 0.040, 0.038"),
    ("1.297 at 100, no better than the MLP, 0.255 at 1\\,000, and then worse, 0.331", "s08_curves",
     "EGNN : test error at 100, 1,000, 10,000: 1.297, 0.255, 0.331"),
    ("raises the test error from 0.255 to 0.543", "s11_leak",
     "EGNN with the leak: test error 0.543, invariance gap 9.5e+00"),
    ("$9.5$ against $2.9\\times10^{-6}$", "s11_leak", "EGNN : test error 0.255, invariance gap 2.9e-06"),
    ("Conformer 94's third moment along its first axis is $+0.0001$", "s09_canonical",
     "conformer 94: third moments along its axes +0.0001, +0.6210, +0.3688"),
    ("its first two spreads are 10.11 and 9.96", "s09_canonical",
     "squared spreads along them 10.11, 9.96, 3.44"),
    ("A nudge of at most 0.023\\,\\AA", "s09_canonical",
     "nudged by at most 0.023 A: its first axis turns by 123 degrees,"),
    ("move by up to 3.25\\,\\AA", "s09_canonical", "its canonical coordinates move by up to 3.25 A"),
    ("more than 90 degrees in 2.5\\,\\%", "s09_canonical",
     "of 1,000 conformers nudged by 0.01 A, 2.5% have an axis that turns by more than 90 degrees"),
    ("right half the time, exactly chance, and a molecule's logit and its mirror image's differ "
     "by 0.0", "s10_mirror",
     "distances only : test accuracy 50.0%; mirror pairs' logits differ by up to 0.0e+00"),
    ("reaches 98.0\\,\\%, and the pairs' logits differ by up to 220", "s10_mirror",
     "with signed volumes: test accuracy 98.0%; mirror pairs' logits differ by up to 2.2e+02"),
]


def output(step):
    return " ".join((OUT / f"{step}.txt").read_text(encoding="utf8").split())


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in output(step), evidence


def table(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data():
    gap = {int(r["n"]): (float(r["plain"]), float(r["augmented"])) for r in table("gap.csv")}
    assert gap[1000] == (0.925, 0.204) and gap[10000] == (0.456, 0.158)
    curves = {int(r["n"]): r for r in table("curves.csv")}
    assert float(curves[100]["distance"]) < float(curves[10000]["mlp"])
    assert float(curves[10000]["egnn"]) > float(curves[1000]["egnn"])
    a, b = table("flip_a.csv"), table("flip_b.csv")
    assert len(a) == len(b) == 8
    assert max(abs(float(p[k]) - float(q[k])) for p, q in zip(a, b, strict=True) for k in "xyz") \
        == pytest.approx(3.25, abs=0.01)
    assert "seventeen times smaller" in TEX and round(0.686 / 0.040) == 17
    assert "fifteen times smaller" in TEX and round(0.588 / 0.040) == 15
    assert "about 7\\,\\%" in TEX and round(100 * 0.133 / 1.877) == 7
