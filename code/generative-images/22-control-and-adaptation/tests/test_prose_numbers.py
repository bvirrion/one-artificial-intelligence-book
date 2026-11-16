"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output;
the figure captions' claims are recomputed from the CSVs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "22-control-and-adaptation"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / "figdata/generative-images" / NAME


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("lifts the overlap of samples with their layout from 0.32 to 0.80", "s04_control_train",
     "joins at zero, step  1500: map agreement 0.797, caption pass rate 0.438"),
    ("leaks into a third of the captions", "s08_drift",
     "LoRA, no prior    : teal asked 0.688 | other colours: teal 0.312, right 0.469"),
    ("agreement goes from 0.32 to 0.89 and the caption pass rate from 0.156 to 0.625",
     "s05_naive", "everything trained, step  1500: map agreement 0.893, caption pass rate 0.625"),
    ("with random joins it moves by 0.13 on average and up to 1.17", "s03_zero_start",
     "joins random : 136,000 trainable, output changed by 0.1253 (largest 1.1669)"),
    ("for a prediction of mean size 0.72", "s03_zero_start", "mean output size 0.7172"),
    ("With the joins at zero the output is unchanged", "s03_zero_start",
     "joins at zero: 136,000 trainable, output changed by 0.0000 (largest 0.0000)"),
    ("The size of tensor a (32) must match the size of tensor b (16)", "s03_zero_start",
     "a 16 x 16 map: The size of tensor a (32) must match the size of tensor b (16)"),
    ("in the first 100 steps they barely move (0.321 to 0.322)", "s04_control_train",
     "joins at zero, step   100: map agreement 0.322, caption pass rate 0.141"),
    ("(0.816 against 0.797, and 0.469 against 0.438)", "s04_control_train",
     "joins random , step  1500: map agreement 0.816, caption pass rate 0.469"),
    ("passes 1.6\\,\\% of its captions, against 15.6\\,\\%", "s04_control_train",
     "joins random , step     0: map agreement 0.122, caption pass rate 0.016"),
    ("at 1.5, 0.847 and 0.516", "s06_strength", "strength 1.5: map agreement 0.847, pass rate 0.516"),
    ("Strength 0 gives the frozen model, the same numbers as step 0", "s06_strength",
     "strength 0.0: map agreement 0.321, pass rate 0.156"),
    ("The adapters add 7\\,296 numbers", "s07_teal",
     "trainable: 7,296 adapter numbers and the new word's 64"),
    ("one time in sixteen", "s08_drift",
     "before adapting   : teal asked 0.062 | other colours: teal 0.000, right 1.000"),
    ("94\\,\\% and 91\\,\\% of the time, never when not asked", "s09_prior",
     "LoRA, prior 1.0   : teal asked 0.906 | other colours: teal 0.000, right 0.969"),
    ("teaches teal better, 0.94 against 0.69", "s09_prior",
     "LoRA, prior 0.5   : teal asked 0.938 | other colours: teal 0.000, right 0.969"),
    ("switched off, the model computes what the frozen one does, to rounding", "s10_merge",
     "adapter off, against base : 9.5e-07"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX
    assert line in out(step)


def test_training_csv():
    rows = {int(r["step"]): r for r in csv.DictReader((FIG / "training.csv").open())}
    assert rows[0]["iou_zero"] == rows[0]["iou_naive"] == "0.321"
    assert max(float(r[k]) for r in rows.values() for k in r if k.startswith("pass")) < 0.7  # the right axis tops at 0.7
    for n in (100, 500, 1500):  # training everything is ahead on both from step 100
        assert float(rows[n]["iou_naive"]) > max(float(rows[n]["iou_zero"]),
                                                 float(rows[n]["iou_random"]))


def test_drift_csv():
    rows = {r["setting"]: r for r in csv.DictReader((FIG / "drift.csv").open())}
    assert rows["no prior"]["leak"] == "0.312" and rows["prior 0.5"]["leak"] == "0.000"
