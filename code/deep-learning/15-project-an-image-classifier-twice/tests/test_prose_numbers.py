"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/deep-learning/15-project-an-image-classifier-twice.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/deep-learning/15-project-an-image-classifier-twice"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("The two Adams agree to $1.1\\times10^{-16}$ after 100 steps", "s01_adam", "torch.optim.Adam 1.1e-16"),
    ("the initial weights have the standard deviation they should", "s01_adam", "weight std 0.0504 against sqrt(2/784) = 0.0505"),
    ("78.2\\,\\% on the 10\\,000 test images, in 3.5 seconds", "s02_micro", "test 0.7816"),
    ("82.2\\,\\% in 1.9 seconds on this laptop: 4.0 points better than micro", "s03_torch", "test 0.8217"),
    ("Means of 82.4 and 82.0\\,\\%, 0.37 points apart, while single seeds range from 79.9 to 83.3\\,\\%", "s04_both",
     "0.8189 0.8249 0.8132 0.8328 0.8278   mean 0.8235"),
    ("Means of 82.4 and 82.0\\,\\%", "s04_both", "0.8217 0.8209 0.7992 0.8326 0.8245   mean 0.8198"),
    ("The two losses differ by 0.044 at step~1", "s04_both", "seed 0 loss gap: step 1 4.4e-02"),
    ("The gap at step~1 is still 0.055", "s05_same_order", "seed 0 loss gap: step 1 5.5e-02"),
    ("The gap at step~1 falls to $1.3\\times10^{-7}$", "s06_same_init", "step 1 1.3e-07, largest 1.8e-04"),
    ("Then it grows, to $1.8\\times10^{-4}$", "s06_same_init", "largest 1.8e-04"),
    ("The test accuracies of the five seeds now agree to 0.17 points or better, and their means are equal", "s06_same_init",
     "0.8154 0.8235 0.8054 0.8278 0.8176   mean 0.8179"),
    ("their means are equal", "s06_same_init", "0.8155 0.8233 0.8068 0.8278 0.8159   mean 0.8179"),
    ("A \\texttt{TypeError} that names two classes called \\texttt{Tensor}", "s07_torch_batch",
     "TypeError: unsupported operand type(s) for @: 'Tensor' and 'Tensor'"),
    ("The largest loss gap over 468 steps is $8.9\\times10^{-16}$", "s08_float64", "step 1 8.9e-16, largest 8.9e-16"),
    ("Every seed gives the same test accuracy in both frameworks", "s08_float64",
     "torch test accuracy, seeds 0-4: 0.8154 0.8235 0.8054 0.8278 0.8176"),
    ("The two correct versions pass with 13 orders of magnitude to spare; every mutant fails, by 3.5 to 34\\,\\%",
     "s09_acceptance", "rearranged           largest relative gap in the loss 1.3e-15   pass"),
    ("every mutant fails, by 3.5 to 34\\,\\%", "s09_acceptance", "no bias correction   largest relative gap in the loss 3.4e-01   FAIL"),
    ("every mutant fails, by 3.5 to 34\\,\\%", "s09_acceptance", "beta2 0.99           largest relative gap in the loss 3.5e-02   FAIL"),
    ("Kaiming's wider first layer lowers the loss by 0.0103 with a spread of 0.0023 over eight seeds", "s11_attribution",
     "Kaiming in micro  loss gap -0.0103 +- 0.0023   accuracy gap +0.48 +- 0.30 points"),
    ("their mean effects, $-0.0007$ and $0.0000$ on the loss", "s11_attribution", "own shuffling     loss gap -0.0007 +- 0.0074"),
    ("their mean effects, $-0.0007$ and $0.0000$ on the loss", "s11_attribution", "float32 in torch  loss gap -0.0000 +- 0.0001"),
    ("The three together give $-0.0110$, and so does the sum of the three alone", "s11_attribution",
     "all three         loss gap -0.0110 +- 0.0081"),
    ("PyTorch's own shuffling gives micro 0.73 points of accuracy", "s11_attribution", "accuracy gap +0.73 +- 1.54 points"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_derived_numbers():
    assert "4.0 points better than micro" in TEX and round(100 * (0.8217 - 0.7816), 1) == 4.0
    assert "0.37 points apart" in TEX and round(100 * (0.8235 - 0.8198), 2) == 0.37
    assert "agree to 0.17 points or better" in TEX
    micro, torch = [0.8154, 0.8235, 0.8054, 0.8278, 0.8176], [0.8155, 0.8233, 0.8068, 0.8278, 0.8159]
    assert round(100 * max(abs(a - b) for a, b in zip(micro, torch, strict=True)), 2) == 0.17
    assert "four units in the last place" in TEX and round(8.9e-16 / 2.22e-16) == 4
    assert "and so does the sum of the three alone" in TEX and round(-0.0007 - 0.0103 - 0.0000, 4) == -0.0110
    assert "the margin shrinks from 13 orders of magnitude to two" in TEX


def test_timings_are_ratios_near_the_text():
    ratios = [float(v) for v in re.findall(r"ratio\s+([\d.]+)", out("s10_speed"))]
    assert "about twice as long overall, and about three times as long in the backward pass" in TEX
    assert 1.4 <= ratios[3] <= 2.6 and 2.2 <= ratios[1] <= 3.8 and ratios[1] == max(ratios)


def test_figure_data_matches_the_steps():
    with (FIG / "gaps.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 468
    first = rows[0]
    assert f"{float(first['nothing_shared']):.1e}" == "4.4e-02" and f"{float(first['same_order']):.1e}" == "5.5e-02"
    assert f"{float(first['same_init']):.1e}" == "1.3e-07"
    assert f"{max(float(r['same_init']) for r in rows):.1e}" == "1.8e-04"
    assert f"{max(float(r['float64']) for r in rows):.1e}" == "8.9e-16"
    with (FIG / "speed.csv").open() as f:
        speed = list(csv.DictReader(f))
    ours = re.findall(r"micro\s+([\d.]+) ms", out("s10_speed"))
    assert [r["micro"] for r in speed] == ours[:3] and np.all(np.array(ours[:3], dtype=float) > 0)
