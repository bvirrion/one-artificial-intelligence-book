"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import math
import re
import struct
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "25-non-contrastive-and-masked-learning"
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / f"figdata/deep-learning/{NAME}"


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("ends at a loss of $-0.930$ and a linear probe of 64.2\\,\\%", "s02_simsiam", "1000  -0.930   0.0950   0.642"),
    ("the loss improves to $-1.000$, the best value it can take, while the probe falls to 21.7\\,\\%",
     "s03_no_stop", "without it                -1.000   0.0005                 3.874   0.217"),
    ("far below the 45.8\\,\\% of the same network untrained", "s10_table", "convolutional, untrained   0.458"),
    ("has the loss $-1$, its minimum", "s01_detector", "a constant output, two views: loss -1.000"),
    ("0.1250 for the isotropic cloud", "s01_detector", "isotropic                  spread 0.1250"),
    ("0 for the constant", "s01_detector", "constant                   spread 0.0000"),
    ("0.0123 for a cloud squeezed around one direction", "s01_detector", "one direction, noise 0.1   spread 0.0123"),
    ("0.0312 for outputs confined to 4 of the 64 directions", "s01_detector", "4 of 64 directions         spread 0.0312"),
    ("untrained encoder and head read 0.0025", "s01_detector", "chapter 24, untrained      spread 0.0025"),
    ("lifts the detector from 0.0024 to about 0.09", "s02_simsiam", "   0     nan   0.0024   0.458"),
    ("The probe dips first, to 29.2\\,\\% at step 100", "s02_simsiam", " 100  -0.710   0.0473   0.292"),
    ("65.1\\,\\% at step 600, 56.4\\,\\% at 800", "s02_simsiam", " 600  -0.891   0.1042   0.651"),
    ("56.4", "s02_simsiam", " 800  -0.848   0.0923   0.564"),
    ("well below the 83.8\\,\\% of InfoNCE", "s10_table", "contrastive (chapter 24)   0.838"),
    ("a detector of 0.0148, thirty times the other, and a loss of $-0.998$; the probe, 19.9\\,\\%",
     "s03_no_stop", "without it, BN on output  -0.998   0.0148                 1.570   0.199"),
    ("It reads 2.662 for the healthy run and 3.874 for the collapsed one", "s03_no_stop",
     "with the stop-gradient    -0.930   0.0950                 2.662   0.642"),
    ("a detector of 0.0004 and a probe of 23.4\\,\\%", "s04_predictor", "no predictor              -1.000   0.0004   0.234"),
    ("take the probe from 64.2 to 67.9\\,\\%, with the detector steady at 0.0995", "s04_predictor",
     "2,000 steps               -0.927   0.0995   0.679"),
    ("The detector rises as SimSiam's did, to 0.0959, and the loss falls to about $-0.87$", "s05_momentum",
     "1000  -0.869   0.0959   0.389"),
    ("the probe ends at 38.9\\,\\%", "s05_momentum", "   0     nan   0.0024   0.458"),
    ("Its loss is the worst of the five, $-0.751$. Its probe, 49.1\\,\\%", "s06_tau", "  1.0  -0.751   0.0747   0.491"),
    ("$\\tau = 0.9$ keeps SimSiam's result, 63.8\\,\\%", "s06_tau", "  0.9  -0.875   0.1065   0.638"),
    ("the three numbers are SimSiam's to every printed digit", "s06_tau", "  0.0  -0.930   0.0950   0.642"),
    ("VICReg reaches 86.3\\,\\%", "s07_vicreg", "VICReg           0.1139   0.863                              11"),
    ("SimSiam's need 2, and BYOL's 3", "s07_vicreg", "SimSiam          0.0950   0.642                               2"),
    ("BYOL's 3", "s07_vicreg", "BYOL, tau 0.99   0.0959   0.389                               3"),
    ("The collapsed run's 22 directions", "s07_vicreg", "SimSiam, no stop 0.0005   0.217                              22"),
    ("the error on hidden patches is 0.0476", "s08_mae", "error on hidden patches 0.0476; each image's mean colour 0.0481"),
    ("scores 0.0481", "s08_mae", "each image's mean colour 0.0481"),
    ("27.8\\,\\% against 25.0\\,\\% untrained and 26.8\\,\\% for the pixels themselves", "s08_mae",
     "untrained probe 0.250"),
    ("27.8", "s08_mae", "trained   probe 0.278"),
    ("26.8", "s10_table", "pixels                     0.268"),
    ("a training loss of 0.0392 against 0.0490", "s09_ratio",
     "  75%    all patches             0.0392            0.0476        0.0481   0.289"),
    ("0.0490", "s09_ratio", "  75%    hidden patches          0.0490            0.0476        0.0481   0.278"),
    ("the probe between 26.1 and 28.7\\,\\%", "s09_ratio", "  25%    hidden patches          0.0489            0.0477        0.0477   0.261"),
    ("28.7", "s09_ratio", "  90%    hidden patches          0.0494            0.0481        0.0494   0.287"),
    ("VICReg leads the methods without labels, 86.3\\,\\%, ahead of InfoNCE's 83.8\\,\\%; SimSiam follows at 64.2\\,\\%",
     "s10_table", "VICReg                     0.863                253"),
    ("Training on the 1\\,000 labels the probe uses gives 96.6\\,\\%", "s10_table",
     "supervised, 1,000 labels   0.966                 69"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def rows(step, start):
    return [line.split() for line in out(step).splitlines()[start:]]


def test_derived_numbers():
    assert round(1 / math.sqrt(64), 4) == 0.125 and round(math.sqrt(4) / 64, 4) == 0.0312
    assert 0.70 <= 0.09 / 0.125 <= 0.75 and "three quarters of $1/\\sqrt{64}$" in TEX
    assert round(0.0148 / 0.0005) == 30
    assert round(64.2 - 45.8, 1) > 0 and round(49.1 - 45.8, 1) == 3.3 and "3.3 points above" in TEX
    assert round(67.9 - 64.2, 1) == 3.7 and "Twice the steps add 3.7 points" in TEX
    assert round(1 / (1 - 0.99)) == 100 and round(1 / (1 - 0.999)) == 1000
    assert 0.25 <= 69 / 253 <= 0.3 and "about a quarter of VICReg's time" in TEX
    assert round(1 - 0.0392 / 0.0490, 2) == 0.2 and "a fifth lower" in TEX
    assert round(27.8 - 25.0, 1) == 2.8 and "by more than 3 points, or at all" in TEX


def test_byol_never_passes_the_untrained_network():
    probes = [float(r[3]) for r in rows("s05_momentum", 3)]
    assert len(probes) == 11 and probes[0] == 0.458 and max(probes[1:]) < 0.458
    assert "has not passed it at any of the eleven checks" in TEX


def test_every_ratio_is_within_0_0013_of_the_mean_colour():
    table = rows("s09_ratio", 2)
    gaps = [float(r[-2]) - float(r[-3]) for r in table]
    assert max(gaps) == pytest.approx(0.0013) and min(gaps) >= 0
    assert "at most 0.0013 below the mean-colour guess" in TEX


def test_the_spread_csv_is_the_printed_runs():
    with (FIG / "spread.csv").open(encoding="utf8") as f:
        table = {int(r["step"]): r for r in csv.DictReader(f)}
    assert sorted(table) == list(range(0, 1001, 10))
    for line in out("s02_simsiam").splitlines()[3:]:
        step, _, detector, _ = line.split()
        assert table[int(step)]["stop"] == detector
    assert table[1000]["no_stop"] == "0.0005" and table[1000]["no_stop_bn"] == "0.0148"
    assert all(float(table[0][k]) == 0.0024 for k in ("stop", "no_stop", "no_stop_bn"))
    assert "All three start near 0.0025" in TEX


def png_size(path):
    with path.open("rb") as f:
        head = f.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", head[16:24])


def test_the_mae_grid_holds_eight_classes_and_three_rows():
    tile = 32 * 3 + 4
    assert png_size(FIG / "mae.png") == (8 * tile - 4, 3 * tile - 4)
