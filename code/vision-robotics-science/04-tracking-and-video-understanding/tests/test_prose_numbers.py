"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("60 frames of $64 \\times 64$ with balls 0, 1 and 2", "s01_clip", "60 frames of 64 x 64, balls [0, 1, 2]"),
    ("ball 1 is 27\\,\\% visible", "s01_clip", "frame 22 0: ( 4.3, 52.9) 1: (26.2, 51.2) 2: (24.5, 50.2) visible 1.00 0.27 1.00"),
    ("45 frames have three, 14 two and one a single detection", "s02_detections", "frames with 0, 1, 2, 3 detections [0, 1, 14, 45]"),
    ("Up to frame 21, balls 0, 1 and 2 are followed by tracks 1, 2 and 0", "s03_nearest", "frame 21: ball 0, 1, 2 followed by track [1, 2, 0]"),
    ("from frame 22 to the end, by tracks 1, 0 and 2", "s03_nearest", "frame 59: ball 0, 1, 2 followed by track [1, 0, 2]"),
    ("balls 1 and 2 exchange tracks at frame 22", "s04_hungarian", "frame 22: ball 0, 1, 2 followed by track [1, 0, 2]"),
    ("Balls 0, 1 and 2 are followed by tracks 1, 2 and 0 at every printed frame", "s05_velocity",
     "frame 59: ball 0, 1, 2 followed by track [1, 2, 0]"),
    ("with \\texttt{max\\_age} 0, 16 tracks for three balls", "s06_misses",
     "max_age 0, miss 0.1: 16 tracks; ball 0, 1, 2 followed by [7, 5, 6]; tracks on two balls: [4, 5]"),
    ("with \\texttt{max\\_age} 5, three tracks, ball 0 followed by one", "s06_misses",
     "max_age 5, miss 0.1: 3 tracks; ball 0, 1, 2 followed by [1, 2, 2]; tracks on two balls: [1, 2]"),
    ("8, 10 and 2 identity switches", "s07_mota", "nearest: 0 misses, 8 identity switches; MOTA 0.998"),
    ("MOTA 0.998, 0.997 and 0.999", "s07_mota", "+ velocity, coasting: 0 misses, 2 identity switches; MOTA 0.999"),
    ("365 misses for all three; 381, 6 and 8 switches; MOTA 0.793, 0.897 and 0.896", "s07_mota",
     "IoU + Hungarian: 365 misses, 6 identity switches; MOTA 0.897"),
    ("365 misses for all three; 381, 6 and 8 switches; MOTA 0.793, 0.897 and 0.896", "s07_mota",
     "nearest: 365 misses, 381 identity switches; MOTA 0.793"),
    ("Turning clips: 0.06 pixels on average but 1.72 the frame after a turn, and 10 switches for IoU, 12 for velocity", "s08_turns",
     "turns: prediction error 0.06 pixels, 1.72 the frame after a turn identity switches {'IoU + Hungarian': 10, '+ velocity': 12}"),
    ("2\\,000 training clips, 48\\,\\% moving right, the background agreeing with the direction in 90\\,\\%", "s09_single_frame",
     "training clips: 2000, moving right 0.48; background agrees with the direction in 0.90"),
    ("Held-out accuracy 0.904 at steps 500, 1\\,000 and 1\\,500, while the loss goes from 0.464 to 0.165", "s09_single_frame",
     "step 500 loss 0.464 held-out accuracy 0.904 step 1000 loss 0.534 held-out accuracy 0.904 step 1500 loss 0.165 held-out accuracy 0.904"),
    ("0.920, 0.492, 0.096, each the share of clips whose background agrees", "s10_shortcut",
     "background agrees in 90% of the clips (drawn 0.920): accuracy 0.920"),
    ("0.920, 0.492, 0.096, each the share of clips whose background agrees", "s10_shortcut",
     "background agrees in 50% of the clips (drawn 0.492): accuracy 0.492"),
    ("0.920, 0.492, 0.096, each the share of clips whose background agrees", "s10_shortcut",
     "background agrees in 10% of the clips (drawn 0.096): accuracy 0.096"),
    ("The frame-difference and spatio-temporal models: 1.000 on all three test sets", "s11_motion",
     "diff: accuracy with the background agreeing in 90% 1.000, 50% 1.000, 10% 1.000"),
    ("The frame-difference and spatio-temporal models: 1.000 on all three test sets", "s11_motion",
     "3d: accuracy with the background agreeing in 90% 1.000, 50% 1.000, 10% 1.000"),
    ("the frame model keeps 0.492 under all five orders", "s12_shuffle", "frame: in order 0.492; frames shuffled, five orders: [0.492, 0.492, 0.492, 0.492, 0.492]"),
    ("the difference model scores from 0.0 to 0.938", "s12_shuffle", "[0.938, 0.108, 0.0, 0.012, 0.106]"),
    ("the 3D model from 0.184 to 0.868", "s12_shuffle", "[0.516, 0.184, 0.492, 0.868, 0.486]"),
]


def output(name):
    return " ".join((OUT / f"{name}.txt").read_text(encoding="utf8").split())


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in output(step), evidence


def table(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data():
    rows = table("mota.csv")
    switches = {(r["regime"], r["tracker"]): int(r["switches"]) for r in rows}
    assert switches == {("complete", "nearest"): 8, ("complete", "iou"): 10, ("complete", "velocity"): 2,
                        ("realistic", "nearest"): 381, ("realistic", "iou"): 6, ("realistic", "velocity"): 8}
    paths = table("paths.csv")
    track = {(int(r["frame"]), int(r["ball"])): int(r["track"]) for r in paths}
    assert track[(21, 1)] == 2 and track[(22, 1)] == 0 and track[(59, 2)] == 2
    assert "0.997 to 0.999 in the first regime and 0.793, 0.897 and 0.896" in TEX


def test_action_figure_data():
    rows = {r["test"]: r for r in table("actions.csv")}
    assert [float(rows[k]["frame"]) for k in rows] == [0.92, 0.492, 0.096, 0.492]
    assert [float(rows[k]["diff"]) for k in rows][:3] == [1.0, 1.0, 1.0]
    assert round(float(rows["shuffled"]["diff"]), 2) == 0.23 and round(float(rows["shuffled"]["3d"]), 2) == 0.51
    assert "on average both fall to chance or below" in TEX
