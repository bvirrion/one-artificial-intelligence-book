"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/17-designing-an-experiment.tex").read_text(
    encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/17-designing-an-experiment"

CLAIMS = [
    ("Six more images right out of 300: a gain of 2.0 points", "s01_claim",
     "gain: +2.0 points on 300 images (6 more right)"),
    ("Three changes.", "s02_changes", "3 changes; optimiser steps per run 540 -> 1400"),
    ("beats the old by 1.87 points on average. The control, with no warm-up, beats it by 1.60",
     "s03_control", "new - old +1.87 points; control - old +1.60 points: 86% of the gain"),
    ("standard deviation of 0.40 points", "s03_control", "old      mean 0.9563  sd 0.0040"),
    ("adds 0.27 points, with a 95\\% interval from 0.01 to 0.52", "s04_one_change",
     "+0.27 points, 95% interval [+0.01, +0.52]"),
    ("helped on five seeds, hurt on one and tied on four", "s04_one_change",
     "helped 5, hurt 1, tied 4"),
    ("refuted in 4 of 1\\,000 replications, and in 132 of 1\\,000", "s05_prediction",
     "refuted in 132 of 1000"),
    ("confirmed every time", "s05_prediction", "confirmed in 2000 of 2000"),
    ("Nineteen seeds see an effect of 0.27 points", "s06_power",
     "seeds to see +0.27 points at 80% power (two-sided 5%): 19"),
    ("160 seeds do it 87\\% of the time", "s06_power", "   160             1.00                 0.87"),
    ("the warm-up's effect is +0.57 points", "s07_small_first",
     "+0.57 [+0.33, +0.81] points"),
    ("and the two lengths rank them in the same order", "s08_transfer",
     "ranked by the full run:  warm-up 100, decay 0.05, hidden 32, batch 64, lr 1e-3"),
    ("the warm-up adds 0.23 points, with an interval from $-0.004$ to 0.47", "s09_registered",
     "+0.23 [-0.004, +0.47] points"),
    ("the listing as printed gives 0.83", "s06_power", "    20             0.83"),
    ("the warm-up adds 0.06 points, with an interval from $-0.05$ to 0.18", "s10_report",
     "warm-up +0.06 [-0.05, +0.18]"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert round(1400 / 540, 1) == 2.6 and 1 / 300 < 0.004
    assert round(100 * (0.9777 - 0.9685), 2) == 0.92 and round(100 * (0.9771 - 0.9685), 2) == 0.86
    assert "is worth 0.92 points over the old one" in TEX and "earn 0.86 of them" in TEX
    assert round(132 / 19, 1) == 6.9 and "about 132" in TEX
    power = (FIG / "power.csv").read_text().splitlines()
    assert power[131].startswith("132,") and float(power[131].split(",")[2]) >= 0.80
    assert float(power[130].split(",")[2]) < 0.80
    assert float(power[18].split(",")[1]) >= 0.80 > float(power[17].split(",")[1])


def test_run_count():
    """The distinct runs of s03 to s10: (recipe, seed, split)."""
    runs = set()
    new = {"warmup": 100, "batch": 32, "epochs": 40}
    def add(cfg, seeds, on="val"):
        runs.update((tuple(sorted(cfg.items())), s, on) for s in seeds)
    old = {"warmup": 0, "batch": 64, "epochs": 30}
    control = {**new, "warmup": 0}
    for cfg in (old, new, control):
        add(cfg, range(10))
    for e in (5, 10, 20, 40):
        add({**new, "epochs": e}, range(10))
        add({**control, "epochs": e}, range(10))
    for e in (10, 40):
        base = {**control, "epochs": e}
        for k, v in {"warmup": 100, "hidden": 32, "lr": 1e-3, "decay": 0.05, "batch": 64}.items():
            add({**base, k: v}, range(10))
    add(new, range(100, 120))
    add(control, range(100, 120))
    for cfg in (old, new, control):
        add(cfg, range(100, 120), "test")
    assert len(runs) == 270 and "270 runs in all" in TEX


def test_figure_data():
    seeds = (FIG / "seeds.csv").read_text().splitlines()
    assert seeds[1] == "0,96.00,98.00,98.00" and len(seeds) == 11
