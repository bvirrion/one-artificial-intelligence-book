"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "06-project-tiny-clips-of-moving-shapes"
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                      (ROOT / f"parts/generative-media/{NAME}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/generative-media" / NAME

CLAIMS = [
    ("the track error of real clips is 0.137 pixels", "s01_spec", "track:  0.137"),
    ("8\\,192 clips with 584 different captions", "s02_data", "8192 training clips (16, 3, 32, 32), 584 different captions"),
    ("green moves right and red up in more than 1\\,100 clips each", "s02_data", "green right: 1160   red up: 1168"),
    ("The autoencoder has 67\\,372 parameters, the denoiser 890\\,224 and the caption encoder 17\\,760", "s03_model",
     "autoencoder: 67372 parameters"),
    ("the denoiser 890\\,224 and the caption encoder 17\\,760", "s03_model",
     "denoiser: 890224 parameters, caption encoder: 17760"),
    ("a training step of batch 32 takes 0.50\\,s", "s03_model", "one training step, batch 32: 0.50 s"),
    ("its track error, 0.384 pixels", "s04_train", "agreement 0.953 track 0.384 flicker 0.004 returns 0.883"),
    ("the denoiser's loss falls from 2.09 to 0.12", "s04_train", "loss 2.094 at the first, 0.123 over the last 500"),
    ("from 0.016 at step 1\\,000 to 0.219 at steps 8\\,000 and 9\\,000, before dipping to 0.172", "s04_train",
     " 1000  0.271      0.016"),
    ("from 0.016 at step 1\\,000 to 0.219 at steps 8\\,000 and 9\\,000, before dipping to 0.172", "s04_train",
     " 9000  0.126      0.219"),
    ("from 0.016 at step 1\\,000 to 0.219 at steps 8\\,000 and 9\\,000, before dipping to 0.172", "s04_train",
     "10000  0.145      0.172"),
    ("The runs took 12, 3 and 62 minutes", "s04_train", "{'ae': '12 min', 'features': '3 min', 'model': '62 min'}"),
    ("on the seen captions its agreement is 0.275", "s05_sample", "     seen     0.275     0.556     0.004     0.781    59.550"),
    ("on the held-out captions its agreement is 0.031", "s05_sample", " held out     0.031     0.572     0.004     0.615"),
    ("Real clips pass all five bands", "s05_sample", "     real     1.000     0.129     0.000     1.000     0.925   5 of 5"),
    ("From weight 1 to 8, agreement rises from 0.102 to 0.391 while the spread of starting places falls from 6.89 to "
     "5.91 pixels, against 7.15 for real clips", "s06_guidance", "real clips: spread 7.15 px"),
    ("From weight 1 to 8, agreement rises from 0.102 to 0.391", "s06_guidance", "     1      0.102         6.89"),
    ("From weight 1 to 8, agreement rises from 0.102 to 0.391", "s06_guidance", "     8      0.391         5.91"),
    ("the spread 0.56 pixels wider", "s06_guidance", "     3      0.258         6.47"),
    ("0.1233 for the run on true pairs, 0.1297 for the run on shuffled ones", "s07_bug",
     "   model: loss over the last 500 steps 0.1233, caption agreement 0.275"),
    ("0.1233 for the run on true pairs, 0.1297 for the run on shuffled ones", "s07_bug",
     "shuffled: loss over the last 500 steps 0.1297, caption agreement 0.016"),
    ("and below 0.096, the agreement of real clips read with shuffled captions", "s07_bug",
     "real clips with the captions shuffled: agreement 0.096"),
    ("agreement 1.000 on correct batches, 0.020 on shuffled ones", "s08_bug_test",
     "shuffle=False: batch agreement 1.000, tiny model's loss, captions swapped / own: 1.005"),
    ("agreement 1.000 on correct batches, 0.020 on shuffled ones", "s08_bug_test",
     "shuffle= True: batch agreement 0.020, tiny model's loss, captions swapped / own: 1.001"),
    ("In the seen captions, 52.1\\,\\% of the objects move as asked", "s09_held_out",
     "seen captions: 1024 objects, 0.521 drawn moving as asked"),
    ("yet only 20.3\\,\\% of them move as asked", "s09_held_out",
     "held-out captions, seen pair: 512 objects, 0.203 drawn moving as asked"),
    ("an object of a held-out pair, 14.6\\,\\%", "s09_held_out",
     "held-out captions, held-out pair: 512 objects, 0.146 drawn moving as asked"),
    ("A green shape asked to move up moves right in 44\\,\\% of the clips, up in 18\\,\\%", "s09_held_out",
     "green asked up: right 44%, down 18%, up 18%, missing 16%, left 5%"),
    ("a yellow one asked to move left moves down in 50\\,\\%, left in 12\\,\\%", "s09_held_out",
     "yellow asked left: down 50%, up 21%, missing 13%, left 12%, right 4%"),
    ("is drawn in 80\\,\\% of the clips, the blue one in 19\\,\\% and the yellow one in 45\\,\\%", "s10_limits",
     "three objects: red, blue, yellow drawn in ['80%', '19%', '45%'] of clips; agreement 0.000"),
    ("a square drawn by the model fills 0.80 of its bounding box", "s10_limits", "red square  : fill 0.80, real clips 1.00"),
    ("a disc 0.81", "s10_limits", "red disc    : fill 0.81, real clips 0.80"),
    ("0.76, where real squares fill 1.00 and real discs 0.80", "s10_limits", "red triangle: fill 0.76, real clips none"),
    ("jump 14.16 pixels at the seam, where an object moves 0.65 a frame", "s10_limits",
     "32 frames as two clips: red moves 0.65 px a frame, and 14.16 px at the seam"),
    ("is not one of the 12 words", "s10_limits", "rotation: ['rotates'] is not one of the 12 words"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_prose_quotes_the_output(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_numbers_by_hand():
    assert round(2.094 / 0.123) == 17 and round(59.55) == 60 and round(0.1297 / 0.1233 - 1, 2) == 0.05
    assert round(0.391 / 0.102, 1) == 3.8 and round((6.89 - 5.91) / 6.89, 2) == 0.14
    assert round(0.258 / 0.391, 2) == 0.66 and round(6.47 - 5.91, 2) == 0.56 and round(0.384 / 0.137, 1) == 2.8
    assert 12 + 3 + 62 == 77 and 16 * 3 * 32 * 32 == 49152 and 1000 // 1000 == 1
    assert round(0.8 / 0.275, 1) == 2.9


def test_training_chart_claims():
    loss = list(csv.DictReader((FIG / "loss.csv").open(encoding="utf8")))
    assert round(float(loss[0]["loss"]), 2) == 1.59 and round(float(loss[-1]["loss"]), 2) == 0.12
    rows = list(csv.DictReader((FIG / "acceptance.csv").open(encoding="utf8")))
    track = [float(r["track"]) for r in rows]
    assert round(track[0], 2) == 4.57 and round(min(track[1:]), 2) == 0.57 and round(max(track[1:]), 2) == 0.82
    assert "1.59 for the first 100 steps, 0.12 for the last" in TEX
    assert "4.57 pixels at step 1\\,000, 0.57 to 0.82 from step 2\\,000" in TEX


def test_guidance_chart_claims():
    rows = {float(r["weight"]): r for r in csv.DictReader((FIG / "guidance.csv").open(encoding="utf8"))}
    a8, a12 = float(rows[8.0]["agreement"]), float(rows[12.0]["agreement"])
    s8, s12 = float(rows[8.0]["spread"]), float(rows[12.0]["spread"])
    assert round(a12 - a8, 3) == 0.024 and round(s8 - s12, 2) == 0.28
    assert "from 8 to 12 the agreement gains only 0.024 more while the spread falls by 0.28" in TEX
