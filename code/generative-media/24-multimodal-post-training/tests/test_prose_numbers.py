"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Timed steps (steps/MEASURED.txt) are checked only for their untimed digits."""

import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "24-multimodal-post-training"
TEX = " ".join(
    re.sub(
        r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}",
        r"\1",
        (ROOT / f"parts/generative-media/{NAME}.tex").read_text(encoding="utf8"),
    ).split()
)
OUT = HERE / "outputs"
FIG = ROOT / f"figdata/generative-media/{NAME}"
CH22 = ROOT / "code/generative-media/22-vision-inside-language-models/outputs"

CLAIMS = [
    ("never says \\emph{yes}", "s01_probe", "'yes' said 0 times"),
    ("16 of 300 answers are \\emph{yes}; the model is right 94.7\\,\\%", "s01_probe",
     "16 of 300 answers are 'yes'; right 94.7%"),
    ("0.0\\,\\% of absent ones: 50.0\\,\\% right", "s01_probe",
     "to absent ones   0.0%, right  50.0%"),
    ("The eager model says \\emph{yes} to 99.0\\,\\% of present objects and to 81.0\\,\\%",
     "s02_eager", "eager   'yes' to present objects  99.0%, to absent ones  81.0%"),
    ("98.4\\,\\% of the time (62 questions)", "s02_eager", "colour    62 questions  'yes'  98.4%"),
    ("81.6\\,\\% (76)", "s02_eager", "shape     76 questions  'yes'  81.6%"),
    ("74.1\\,\\% (162)", "s02_eager", "nothing  162 questions  'yes'  74.1%"),
    ("With a blank image: 54.7 and 49.7\\,\\%", "s03_blind",
     "blank image     'yes' to present objects  54.7%, to absent ones  49.7%"),
    ("The image changes 41.8\\,\\%", "s03_blind", "answers the image changes: 41.8%"),
    ("chosen \\emph{yes} in 2\\,491", "s04_pairs", "share 0.5: 5,000 pairs, chosen 'yes' in 2,491"),
    ("other questions right 70.4\\,\\%", "s05_dpo", "other questions right  70.4%"),
    ("0.0 and 0.0, other questions 18.4", "s05_dpo", "other questions right  18.4%"),
    ("65.0 and 29.0, other questions 58.4", "s05_dpo", "other questions right  58.4%"),
    ("53.0 and 13.0, other questions 72.0", "s05_dpo", "other questions right  72.0%"),
    ("66 from the absent-only run (\\emph{nnnnnnnnnnnn} 39 times)", "s05_dpo",
     "neither yes nor no: 66, commonest [('nnnnnnnnnnnn', 39)"),
    ("121 from the balanced run (\\emph{centre} 27 times, \\emph{right} 13, \\emph{cree} 10)",
     "s05_dpo", "neither yes nor no: 121, commonest [('centre', 27), ('right', 13), ('cree', 10)]"),
    ("after 10 steps the model invents 47.7\\,\\% of absent objects and confirms 76.0\\,\\%",
     "s08_overcorrect", "step  10  recall  76.0%  invented  47.7%"),
    ("after 20, 1.3 and 8.3", "s08_overcorrect", "step  20  recall   8.3%  invented   1.3%"),
    ("their best is step~60, recall 98.0\\,\\%, invented 69.3", "s08_overcorrect",
     "step  60  recall  98.0%  invented  69.3%"),
    ("94.0 and 60.7 at step~150, 88.0 and 50.7 at 200", "s08_overcorrect",
     "step 200  recall  88.0%  invented  50.7%"),
    ("86.3 and 35.3 at 250", "s08_overcorrect", "step 250  recall  86.3%  invented  35.3%"),
    ("ranks stage~2 first ($-0.872$, \\emph{yes} 0.0\\,\\%)", "s06_text_grader",
     "stage2        text grader -0.872   'yes'   0.0%"),
    ("the absent-only run ($-9.099$)", "s06_text_grader", "dpo-absent    text grader -9.099"),
    ("the text grader prefers the eager answer on 180", "s06_text_grader",
     "differ on 263 questions; the text grader prefers eager's answer on 180"),
    ("the likelihood run first, 70.0\\,\\% right", "s07_image_grader",
     "dpo-nll       image grader, right  70.0%"),
    ("the absent-only run, 44.5", "s07_image_grader", "dpo-absent    image grader, right  44.5%"),
    ("it gives the eager model 105", "s07_image_grader", "prefers eager's answer on 105"),
    ("balanced DPO takes the suite to 0.36", "s09_text_regression",
     "dpo-balanced          0.36        0.35"),
    ("the likelihood term holds it at 0.41", "s09_text_regression", "dpo-nll               0.41"),
    ("With silence: count 59.0\\,\\%, question 74.0, first word 0.0", "s10_audio_too",
     "silence      count  59.0%  question  74.0%  first word   0.0%"),
    ("90, 103 and 107 sentences", "s10_audio_too", "{2: 90, 3: 103, 4: 107}"),
    ("1.80\\,s of silence becomes 27 units", "s10_audio_too", "silence of 1.80 s is 27 units"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_chapter_22_numbers():
    blind = (CH22 / "s06_blind.txt").read_text(encoding="utf8")
    assert "shape  37.9" in blind and "exists  94.2" in blind
    assert "37.9\\,\\% on the shape question" in TEX and "correctly 94.2\\,\\%" in TEX


def test_by_hand():
    assert round(81.0 - 69.3, 1) == 11.7 and round(99.0 - 86.3, 1) == 12.7
    assert (99 - 81, 65 - 29, 53 - 13) == (18, 36, 40)
    assert round(100 * 107 / 300, 1) == 35.7
    for phrase in ("costs 12.7 points of recall", "from 18.0 points", "36.0 for the balanced run",
                   "40.0 with the likelihood term", "35.7\\,\\% for always answering"):
        assert phrase in TEX


def test_charts():
    rows = {r["object"]: r for r in csv.DictReader(open(FIG / "shares.csv", encoding="utf8"))}
    assert rows["colour"]["image"] == "98.4" and rows["present"]["blank"] == "54.7"
    graders = {r["model"]: r for r in csv.DictReader(open(FIG / "graders.csv", encoding="utf8"))}
    assert graders["stage2"]["text"] == "-0.872" and graders["dpo-nll"]["image"] == "70.0"
    curves = list(csv.DictReader(open(FIG / "curves.csv", encoding="utf8")))
    assert curves[0]["nll_invented"] == "81.0" and curves[-1]["balanced_recall"] == "65.0"
