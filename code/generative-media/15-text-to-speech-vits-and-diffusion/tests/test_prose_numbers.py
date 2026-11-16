"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output."""

import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(
    re.sub(
        r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}",
        r"\1",
        (ROOT / "parts/generative-media/15-text-to-speech-vits-and-diffusion.tex").read_text(
            encoding="utf8"
        ),
    ).split()
)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/generative-media/15-text-to-speech-vits-and-diffusion"

CLAIMS = [
    ("keeps 0.65 of their fine detail, 0.696 against 1.071", "s01_condition",
     "fine detail: real 1.071, condition 0.696 (0.65 of real)"),
    ("0.123 from the real frames", "s01_condition", "mean |real - condition| 0.123"),
    ("568\\,648 parameters", "s01_condition", "denoiser: 568,648 parameters"),
    ("from 0.0840 at step 500 to 0.0367 at step 4\\,000", "s02_train", "4000   0.0367"),
    ("7.5 minutes of one thread", "s02_train", "trained in 7.5 min"),
    ("keep 0.68 of it and read at 35.8\\,\\% WER", "s03_variance_back",
     "chapter 14       detail 0.746 (0.68 of real), WER  35.8%"),
    ("1.99 times real speech's detail and read at 39.2\\,\\%", "s03_variance_back",
     "diffusion, 100   detail 2.189 (1.99 of real), WER  39.2%"),
    ("At 4 steps the frames carry 14.26 times", "s04_steps", "4     15.676 (14.26)    66.7%"),
    ("at 25, 2.31 and 35.0\\,\\%", "s04_steps", "25      2.538 (2.31)    35.0%"),
    ("at 0.5, 0.84 of it and the lowest WER, 25.0\\,\\%", "s06_temperature",
     "0.5      0.924 (0.84)    25.0%   0.095"),
    ("at 1, 2.26 and 37.5\\,\\%", "s06_temperature", "1.0      2.489 (2.26)    37.5%   0.218"),
    ("Their fine detail, 0.53 of real speech's", "s06_temperature",
     "0.0      0.588 (0.53)    35.0%   0.000"),
    ("the path of score $-10.642$, the best of all 84", "s07_mas", "score -10.642, over 84 paths"),
    ("agree on all 200", "s07_mas", "on 200 of 200 random 6 x 30 matrices"),
    ("2.41 frames from the truth on average, 37.7\\,\\%", "s08_end_to_end",
     "mean |error| 2.41 frames, 37.7% within one frame"),
    ("0.70 of real speech's fine detail and read at 47.5\\,\\% WER", "s08_end_to_end",
     "detail 0.769 (0.70 of real), WER 47.5%"),
    ("6.9 minutes of one thread", "s08_end_to_end", "trained in 6.9 min"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_charts():
    rows = list(csv.DictReader(open(FIG / "band_detail.csv", encoding="utf8")))
    assert len(rows) == 40
    steps = {r["steps"]: r for r in csv.DictReader(open(FIG / "steps.csv", encoding="utf8"))}
    assert set(steps) == {"4", "10", "25", "100"}
    assert steps["4"]["diffusion_wer"] == "66.67" and steps["25"]["diffusion_wer"] == "35.00"
