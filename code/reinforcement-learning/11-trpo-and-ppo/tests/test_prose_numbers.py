"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/reinforcement-learning" / HERE.name
CLAIMS = [
    ("balances the pole for 142 to 271 moves", "s01_big_step", "141.7"),
    ("balances the pole for 142 to 271 moves", "s01_big_step", "270.6"),
    ("The policy now lasts 13 to 66 moves", "s01_big_step", "13.1"),
    ("The policy now lasts 13 to 66 moves", "s01_big_step", "65.8"),
    ("a KL divergence of 0.3 to 2.1", "s01_big_step", "0.308"),
    ("a KL divergence of 0.3 to 2.1", "s01_big_step", "2.082"),
    ("back between 85 and 256", "s01_big_step", "85.3"),
    ("back between 85 and 256", "s01_big_step", "256.4"),
    ("learn to fall: 9.3 to 9.5 moves", "s02_reuse", "   9.3               0.0000   15.802"),
    ("by a KL of 16 to 76", "s02_reuse", "76.480"),
    ("after steps of KL 2.0 and 3.3", "s02_reuse", "500.0               0.0012    1.974"),
    ("after steps of KL 2.0 and 3.3", "s02_reuse", "500.0               0.0009    3.308"),
    ("matches the true gain to $4 \\times 10^{-15}$", "s03_lemma", "to 4e-15"),
    ("0.2291 against a true 0.2312", "s03_lemma", "0.2312     0.2291"),
    ("4.61 against 5.90 at the last", "s03_lemma", "5.9005     4.6130"),
    ("0.589 for a gap of 0.0022", "s03_lemma", "0.0022    0.589"),
    ("1.29 at a KL of 4.9", "s03_lemma", "4.9460      5.9005     4.6130  1.2875"),
    ("needs 14, 19 and 22 steps", "s04_natural", "0.10               19                 14"),
    ("needs 14, 19 and 22 steps", "s04_natural", "0.01               22                 14"),
    ("matches $F$ to $4 \\times 10^{-7}$", "s05_cg", "3.8e-07"),
    ("Only 4 of 4\\,610 eigenvalues", "s05_cg", "0.01: 4 of 4610"),
    ("error to $5 \\times 10^{-4}$", "s05_cg", "10 iterations: relative error 5.4e-04"),
    ("218 to 500 moves", "s06_trpo", "217.8"),
    ("taken 62 to 77\\%", "s06_trpo", "0.77"),
    ("the largest KL is 0.0096 to 0.0100", "s06_trpo", "0.0096"),
    ("Loss 0.1, approximate KL 0.033, clip fraction 2/3", "s08_hand", "loss 0.1000  approximate KL 0.0330  clip fraction 0.6667"),
    ("All five seeds stand: 364 to 500 moves", "s09_ppo", "364.0"),
    ("more than 0.035, and the clip acted on 2 to 5\\%", "s09_ppo", "0.035                                0.037"),
    ("more than 0.035, and the clip acted on 2 to 5\\%", "s09_ppo", "0.020"),
    ("more than 0.035, and the clip acted on 2 to 5\\%", "s09_ppo", "0.049"),
    ("0.0016 to 0.0045 against TRPO's 0.0058 to 0.0073", "s09_ppo", "0.0016"),
    ("0.0016 to 0.0045 against TRPO's 0.0058 to 0.0073", "s06_trpo", "0.0058"),
    ("15.802 and 20.653 on seeds 0 and 2 in both", "s10_ratio_one", "15.802"),
    ("15.802 and 20.653 on seeds 0 and 2 in both", "s10_ratio_one", "20.653"),
    ("The clip fraction is 0.000 on every seed", "s10_ratio_one", "1.974                                0.000"),
    ("348 to 500 moves", "s11_details", "347.6"),
    ("the largest KL falls to 0.014--0.018", "s11_details", "0.018"),
    ("7.9 to 8.9 of its 10 epochs", "s11_details", "7.9"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8")


def test_reuse_and_ratio_one_fall_on_the_same_seeds():
    rows = [(OUT / f"{s}.txt").read_text(encoding="utf8").splitlines()[3:] for s in ("s02_reuse", "s10_ratio_one")]
    assert [r.split()[1] for r in rows[0]] == [r.split()[1] for r in rows[1]]


def test_runs_caption():
    seconds = {r["method"]: r for r in csv.DictReader((FIG / "seconds.csv").open())}
    assert "Each run took 4.6 to 7.2 seconds of one core" in TEX
    assert min(float(r["low"]) for r in seconds.values()) == 4.6
    assert max(float(r["high"]) for r in seconds.values()) == 7.2
    kl = list(csv.DictReader((FIG / "kl.csv").open()))
    assert max(float(r["trpo_max"]) for r in kl) <= 0.01
    assert max(float(r["ppo_max"]) for r in kl) == pytest.approx(0.035, abs=5e-4)
