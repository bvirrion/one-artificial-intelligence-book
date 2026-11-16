"""Each number the prose quotes from a run: the phrase is in the text, and the line in the output;
the figure caption's claims are recomputed from the CSV."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "26-project-a-small-text-conditional-model"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / "figdata/generative-images" / NAME


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("20\\,000 training scenes, 9\\,908 of them with two objects, use 20 of the 24", "s02_data",
     "training scenes 20,000, 9,908 with two objects; colour-shape pairs 20 of 24"),
    ("a scale factor of 2.206", "s03_first_stage", "scale factor 2.206; rebuild error 0.0003"),
    ("pass 98.0\\,\\% of the validation captions in full", "s03_first_stage", "all 0.980"),
    ("falls from 0.566 to 0.404", "s05_train", "0.566 0.457 0.422 0.409 0.404"),
    ("passes 67.6\\,\\% of the captions in full; at scale 3, 94.9", "s06_guidance",
     "scale 1.0: count 0.934, colour 0.867, shape 0.699, size 0.688, place 0.828, all 0.676"),
    ("to 66.8\\,\\% at 7.5", "s06_guidance", "place 0.730, all 0.668"),
    ("5 steps lose 12 points", "s06_guidance", " 5 steps: shape 0.836, place 0.863, all 0.824"),
    ("a terminal SNR of $2 \\times 10^{-5}$", "s07_card", "end SNR 2.0e-05"),
    ("137.6, is to be read against 124.6", "s07_card", "Frechet, real val 124.563"),
    ("Precision 0.844 and recall 0.888", "s07_card", "recall            0.888"),
    ("744\\,260 parameters", "s07_card", "model: 744,260 parameters"),
    ("the full pass rate falls from 0.949 to 0.629", "s08_held_out",
     "held-out combinations   0.887  0.633  0.633  0.863  0.961  0.629"),
    ("Two-object captions pass 91.7\\,\\% in full, one-object captions 97.8", "s09_failures",
     "checker          , 2 object(s) (120): count 0.958, place 0.942, all 0.917"),
    ("it passes 0.983 where the real checker passes none", "s09_failures",
     "mutant, no counts, two-object scenes, one-object captions: all 0.983"),
    ("the real checker passes none", "s09_failures",
     "checker          , two-object scenes, one-object captions: all 0.000"),
    ("$2.64 \\times 10^{7}$ FLOPs a call and its run $5.1 \\times 10^{13}$", "s10_gpu_tier",
     "2.64e+07 FLOPs a call; 10,000 steps of 64: 5.1e+13 FLOPs"),
    ("$3.5 \\times 10^{17}$ for 200\\,000 steps of 256", "s10_gpu_tier",
     "2.26e+09 FLOPs a call; 200,000 steps of 256: 3.5e+17 FLOPs"),
    ("Rebuilt scenes differ from the originals by a mean squared error of 0.0003", "s03_first_stage",
     "rebuild error 0.0003"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX
    assert line in out(step)


def test_guidance_csv():
    rows = list(csv.DictReader((FIG / "guidance.csv").open()))
    for part in ("colour", "shape", "place", "count", "all"):
        best = max(rows, key=lambda r: float(r[part]))["scale"]
        assert best in ("2.0", "3.0")  # every part peaks at scale 2 to 3
    last = {k: float(rows[-1][k]) for k in ("colour", "shape", "place", "count")}
    assert max(last, key=last.get) == "count" and min(last, key=last.get) == "shape"
