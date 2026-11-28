"""Each number chapter 1's prose quotes from a run: the phrase is in the text, and the number is in the output, or,
for measured steps, inside the range the prose's words allow, so that a recapture that contradicts the text fails."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/01-what-a-training-step-costs.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/hardware/01-what-a-training-step-costs"


def out(stem):
    return (OUT / f"{stem}.txt").read_text(encoding="utf8")


def nums(line):
    return [float(x.replace(",", "")) for x in re.findall(r"[-+]?\d[\d,]*\.?\d*", line)]


CLAIMS = [
    ("with the loss and the optimiser, they are 97.6\\,\\% of the FLOPs", "s06_flops", "97.6%"),
    ("A step of a model with two blocks makes 2\\,378 operator calls, of 114 different operators", "s04_profiler",
     "114 operators, 2378 calls a step"),
    ("Matrix products are 97.6\\,\\% of the FLOPs", "s06_flops", "912,261,120  97.6%"),
    ("The loss is 0.5\\,\\% of the FLOPs", "s06_flops", "4,866,048   0.5%"),
    ("TINY's step takes about 1.4\\,ms for 1\\,366 operator calls", "s10_tiny", "1366 operator calls"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_measured_claims():
    one = nums(out("s01_stopwatch").splitlines()[1])[2]
    rep = out("s02_repeat").splitlines()
    first, median, ratio = nums(rep[1])[0], nums(rep[2])[-1], nums(rep[4])[0]
    lo, hi = nums(rep[3])[-2:]
    assert 23 < one < 31 and "The step took about 27\\,ms" in TEX
    assert 12.5 < median < 15.5 and "The median of 30 steps is about 14\\,ms" in TEX
    assert 12.5 < lo < 14 and 14 < hi < 16.5 and "between about 13 and 15\\,ms" in TEX
    assert 1.3 < first / median < 2.1 and 1.3 < ratio < 2.1 and "1.4 to 2 times as long" in TEX
    assert 1.7 < one / median < 2.1 and "nearly twice the steady one" in TEX
    ph = {line[:18].strip(): nums(line[18:])[0] for line in out("s03_phases").splitlines()[1:]}
    assert 1.3 < ph["backward"] / ph["forward and loss"] < 1.7 and "about one and a half times" in TEX
    assert (ph["clip"] + ph["AdamW"]) / ph["whole step"] < 0.13 and "together take about a tenth" in TEX


def shares(stem, col):
    rows = {}
    for line in out(stem).splitlines()[2:-1] if stem != "s05_attribute" else out(stem).splitlines()[1:-1]:
        rows[line[:31].strip()] = float(line[31:].split()[col].rstrip("%"))
    return rows


def test_attribution_claims():
    s4 = {line.split()[0]: line.split()[1:] for line in out("s04_profiler").splitlines()[3:-1]}
    mm = ("aten::mm", "aten::addmm", "aten::bmm")
    assert sorted(int(s4[k][0]) for k in mm) == [1, 2, 3] and "rank first, second and third by self time" in TEX
    assert s4["aten::mm"][1] == "35" and "\\texttt{aten::mm}, called 35 times a step" in TEX
    assert s4["aten::copy_"][1] == "175" and "\\texttt{aten::copy\\_}, called 175 times" in TEX
    assert all(4 <= int(r[0]) <= 10 and 1 < float(r[3].rstrip("%")) < 7 for k, r in s4.items() if k not in mm)
    share = sum(float(s4[k][3].rstrip("%")) for k in mm)
    assert 45 < share < 56 and "about half of the operators' time" in TEX
    s5 = shares("s05_attribute", 2)
    assert 45 < s5["matrix products"] < 56 and "Matrix products take about half." in TEX
    middle = ("loss", "GELU and elementwise", "clip and AdamW", "copies and fills", "views, autograd, dispatch")
    assert all(5 <= s5[k] <= 14 for k in middle) and "between a twentieth and a tenth each" in TEX
    assert s5["layer norms"] < 4 and s5["embeddings"] < 1
    s6 = shares("s06_flops", 2)
    assert 8 < s6["loss"] < 11 and "about a tenth of the time" in TEX
    assert 12 < s6["copies and fills"] + s6["views, autograd, dispatch"] < 16 and "about one step in seven" in TEX
    s7 = {line[:31].strip(): line[31:].split() for line in out("s07_rates").splitlines()[2:-2]}
    mm = float(s7["matrix products"][1])
    assert mm > 100 and "over a hundred billion FLOPs a second" in TEX
    slow = [float(s7[k][1]) for k in ("loss", "GELU and elementwise", "attention softmax, mask, scale",
                                      "clip and AdamW")]
    assert all(2 < v < 5 for v in slow) and "ran at two to five" in TEX
    assert 28 < mm / max(slow) and mm / min(slow) < 52 and "about thirty to fifty times slower" in TEX
    assert 15 < float(s7["layer norms"][1]) < 25 and "the layer norms at about twenty" in TEX
    cap = nums(out("s07_rates").splitlines()[-1])[0]
    assert 1.8 < cap < 2.3 and "about two times faster, never more" in TEX


def test_module_and_size_claims():
    m = {line[:22].strip(): nums(line[22:]) for line in out("s08_modules").splitlines()[1:-1]}
    att = [m["block 0 attention"][0], m["block 1 attention"][0]]
    ff = [m["block 0 feed-forward"][0], m["block 1 feed-forward"][0]]
    assert all(0.8 < a / f < 1.25 for a, f in zip(att, ff, strict=True)) and "takes as long as the feed-forward" in TEX
    assert m["head"][0] < min(att + ff) and "takes less time than both" in TEX
    sweep = out("s09_sweep").splitlines()
    t1, t64 = nums(sweep[1])[1], nums(sweep[7])[1]
    assert 2.2 < t1 < 3.2 and 42 < t64 < 55 and 15 < t64 / t1 < 22 and "18 times as long" in TEX
    a, b = nums(sweep[8])
    assert 1.5 < a < 2.6 and "about 2\\,ms" in TEX
    f16, f1 = nums(sweep[9])[0], nums(sweep[9])[2]
    assert 12 < f16 < 20 and f1 > 50 and "at $B = 16$ a sixth" in TEX
    tiny = out("s10_tiny").splitlines()
    assert 0.8 < nums(tiny[1])[4] < 1.3 and "about one microsecond each" in TEX
    assert 7 < nums(tiny[1])[-1] < 14 and "its matrix products are a tenth" in TEX
    cost = out("s11_profiler_cost").splitlines()
    small, tinyc = nums(cost[2]), nums(cost[1])
    assert 5 < small[2] < 20 and 38 < tinyc[2] < 70 and "about a tenth slower, and TINY's four tenths or more" in TEX
    assert 0.3 < small[3] < 0.9 and "about half a microsecond here" in TEX


def test_figure_data():
    rows = list(csv.DictReader((FIG / "measured_share.csv").open(encoding="utf8")))
    assert rows[0]["class"] == "matrix products" and 45 < float(rows[0]["time"]) < 56
    assert float(rows[0]["flops"]) == 97.6
    batch = list(csv.DictReader((FIG / "measured_batch.csv").open(encoding="utf8")))
    assert [int(r["B"]) for r in batch] == [1, 2, 4, 8, 16, 32, 64]
    per_token = [float(r["us_token"]) for r in batch]
    assert per_token[0] > 3 * per_token[-1]
