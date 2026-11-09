"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "21-transfer-learning"
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / f"figdata/deep-learning/{NAME}"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("A linear model on the pixels classifies 62.6\\,\\% of the test images right", "s04_features",
     "pixels             (1600 features): 0.549 with 100 labels, 0.626 with 1000"),
    ("between 71.8 and 87.4\\,\\%, depending on its seed", "s09_scratch", "seed 0: 0.718\nfrom scratch, seed 1: 0.874"),
    ("trained for the same ten epochs, gets 91.6\\,\\%", "s07_fine_tune", "head 1e-2, backbone 1e-4: 0.916"),
    ("one learning rate of $10^{-2}$ for everything, it falls to 23.4\\,\\%", "s08_one_rate",
     "one rate of 1e-02 for everything: 0.234; the backbone moved 160.7%"),
    ("30\\,000 training images", "s01_split", "Trouser, Pullover, Dress, Coat - 30000 training images"),
    ("90.6\\,\\% on the source's test images. 54 tensors", "s02_source",
     "test accuracy 0.906\nsource mean and spread: 0.1538, 0.2984\nsaved: 54 tensors"),
    ("The two tensors of the last layer are missing", "s03_load", 'Missing key(s) in state_dict: "8.weight", "8.bias".'),
    ("81.2\\,\\% with 100 labels and 89.0\\,\\% with 1\\,000; on the 1\\,600 pixels, 54.9 and 62.6\\,\\%", "s04_features",
     "pretrained network ( 64 features): 0.812 with 100 labels, 0.890 with 1000"),
    ("Even random weights beat the pixels (77.4\\,\\% with 1\\,000 labels)", "s04_features",
     "untrained network  ( 64 features): 0.613 with 100 labels, 0.774 with 1000"),
    ("83.5\\,\\%, and only the head's two tensors changed", "s05_freeze",
     "frozen backbone, head trained: 0.835\nentries of the state dict that changed: ['8.weight', '8.bias']"),
    ("75.4\\,\\% instead of 83.5\\,\\%. 29 entries changed", "s06_bn_drift",
     "left in training mode, head trained: 0.754\nentries of the state dict that changed: 29"),
    ("91.6\\,\\%, with the backbone moved by 5.2\\,\\% of its size", "s07_fine_tune", "0.916; the backbone moved 5.2%"),
    ("At $10^{-4}$ for everything the backbone is safe and the head too slow (90.4\\,\\%); at $10^{-3}$, 88.0\\,\\%",
     "s08_one_rate", "one rate of 1e-04 for everything: 0.904; the backbone moved 7.4%\n"
                     "one rate of 1e-03 for everything: 0.880"),
    ("the optimiser holds the head's two tensors, while 29 have gradients", "s10_stale",
     "tensors in the optimiser: 2, with a gradient: 29"),
    ("at 75.9\\,\\% against 91.6\\,\\%", "s10_stale", "stage 2, everything: 0.759; the backbone moved 0.0%"),
    ("71.8, 87.4 and 80.5\\,\\% for three seeds", "s09_scratch", "seed 2: 0.805"),
    ("Scaled as the source was, 83.5\\,\\%; with the target's own mean and spread, 81.1\\,\\%; not scaled at all,"
     " 51.5\\,\\%", "s12_scaling", "(0.154, 0.298): 0.835"),
    ("81.1\\,\\%", "s12_scaling", "(0.127, 0.271): 0.811"),
    ("51.5\\,\\%", "s12_scaling", "(0.000, 1.000): 0.515"),
    ("91.4\\,\\% with 1\\,000 labels, against 89.7\\,\\% on the source's features", "s13_plain",
     "pixels             (784 features): 0.856 with 100 labels, 0.914 with 1000"),
    ("89.7\\,\\%", "s13_plain", "pretrained network ( 64 features): 0.829 with 100 labels, 0.897 with 1000"),
    ("92.8\\,\\% from scratch, 93.3\\,\\% from a source with true labels, 87.2\\,\\% from a source with shuffled labels",
     "s14_digits", "scratch                : 30 labels of 7, 8, 9 -> 0.928"),
    ("93.3\\,\\%", "s14_digits", "source, true labels    : 30 labels of 7, 8, 9 -> 0.933"),
    ("87.2\\,\\%", "s14_digits", "source, shuffled labels: 30 labels of 7, 8, 9 -> 0.872"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def scores(step):
    return [float(v) for v in re.findall(r": (0\.\d+)", out(step))]


def test_derived_numbers():
    pixels, untrained, pretrained = (re.findall(r"0\.\d{3}", line) for line in out("s04_features").splitlines()[1:])
    assert "beat 1\\,600 pixels by 26 points" in TEX and round(100 * (float(pretrained[0]) - float(pixels[0]))) == 26
    assert round(100 * (float(pretrained[1]) - float(pixels[1]))) == 26
    assert "11.6 points with 1\\,000 labels" in TEX and round(100 * (0.890 - 0.774), 1) == 11.6
    assert "here down by 8 points" in TEX and round(100 * (0.835 - 0.754)) == 8
    seeds = scores("s09_scratch")
    assert "moves the score by 15.6 points" in TEX and round(100 * (max(seeds) - min(seeds)), 1) == 15.6
    assert "fine-tuning's 91.6\\,\\% is above all three" in TEX and max(seeds) < 0.916
    assert "which loses 32 points" in TEX and round(100 * (0.835 - 0.515)) == 32
    assert "lose 2.4 points" in TEX and round(100 * (0.835 - 0.811), 1) == 2.4
    assert "$1/0.298 = 3.4$" in TEX and round(1 / 0.298, 1) == 3.4
    assert "worse, by 5.6 points on average and on four seeds of five" in TEX
    assert round(100 * (0.928 - 0.872), 1) == 5.6
    scratch = [0.90, 0.88, 0.94, 0.97, 0.95]
    shuffled = [0.83, 0.89, 0.83, 0.88, 0.94]
    assert f"(seeds: {' '.join(f'{s:.2f}' for s in scratch)})" in out("s14_digits")
    assert f"(seeds: {' '.join(f'{s:.2f}' for s in shuffled)})" in out("s14_digits")
    assert sum(b < a for a, b in zip(scratch, shuffled, strict=True)) == 4
    assert "memorise 972 meaningless labels" in TEX


def curve():
    with (FIG / "curve.csv").open(encoding="utf8") as f:
        return {int(row["n"]): {k: float(v) for k, v in row.items() if k != "n"} for row in csv.DictReader(f)}


def test_the_curve_csv_is_the_printed_table():
    rows = curve()
    assert sorted(rows) == [30, 100, 300, 1000, 3000]
    for n, row in rows.items():
        line = next(x for x in out("s11_curve").splitlines() if x.split() and x.split()[0] == str(n))
        assert [float(v) for v in line.split()[1::2]] == list(row.values())


def test_the_curve_paragraph():
    rows = curve()
    spreads = {int(x.split()[0]): [float(s.strip("()")) for s in x.split()[2::2]]
               for x in out("s11_curve").splitlines()[2:]}
    assert "with 30 labels, 70.7\\,\\% against 50.0\\,\\% for scratch with 1\\,000 steps, a lead larger" in TEX
    assert 0.707 - 0.500 > max(spreads[30])
    assert rows[30]["fine_tune"] == 0.707 and rows[30]["scratch_1000"] == 0.500
    assert "with 100, 84.5 against 72.4\\,\\%" in TEX and rows[100]["scratch_1000"] == 0.724
    assert "(89.6 against 89.3\\,\\%)" in TEX and rows[300]["scratch_1000"] > rows[300]["fine_tune"]
    for n in (1000, 3000):  # within their spreads
        gap = abs(rows[n]["fine_tune"] - rows[n]["scratch_1000"])
        assert gap <= max(spreads[n][2], spreads[n][4])
    assert "scratch with 300 steps ranges over 32 points at 1\\,000 labels" in TEX and spreads[1000][3] == 0.32
    assert "its spread stays at 3 points" in TEX and max(s[2] for n, s in spreads.items() if n >= 300) == 0.03
    assert "from 85.3 to 90.7\\,\\% between 300 and 3\\,000" in TEX
    assert rows[300]["probe"] == 0.853 and rows[3000]["probe"] == 0.907
    assert "spreads up to 32 points" in TEX
    assert "for 99 minutes on this laptop" in TEX


def test_one_seed_of_scratch_ended_at_53_9():
    import json

    from lab.runcache import cache_dir, fingerprint
    source = f"dl21-source-40-{fingerprint(HERE / 'source_task.py')}"
    run = cache_dir() / f"dl21-curve-{fingerprint(HERE / 'curve_task.py', source)}.json"
    if not run.exists():
        pytest.skip("the curve has not been run on this machine")
    rows = json.loads(run.read_text())["rows"]
    assert "one seed ending at 53.9\\,\\%" in TEX
    assert any(r["n"] == 1000 and r["scratch_300"] == 0.539 for r in rows)
    assert round(sum(r["seconds"] for r in rows) / 60) == 99
