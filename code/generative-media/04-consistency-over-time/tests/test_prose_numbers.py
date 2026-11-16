"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                      (ROOT / "parts/generative-media/04-consistency-over-time.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
DATA = "           data: flicker 0.000, speed 0.55 px a frame, 100% square frames"

CLAIMS = [
    ("in 31 clips of 32 it does not come out", "s07_occluder", " context 4: 1 hidden:   3%"),
    ("dimming every other frame gives 0.223", "s01_flicker_metric", "every other frame dimmed: flicker 0.223"),
    ("the speed, 0.55 pixels a frame, unchanged", "s01_flicker_metric", "data: flicker 0.000, speed 0.55"),
    ("for this blue square", "s01_flicker_metric", "(-0.60,-0.30,+0.90)"),
    ("a flicker of 0.684, and the square jumps 4.18 pixels a frame", "s02_per_frame_noise",
     "fresh noise: flicker 0.684, speed 4.18 px a frame,  99% square frames"),
    ("Each frame is a clean square, 99\\,\\% of them", "s02_per_frame_noise", " 99% square frames"),
    ("No flicker at all, and no motion at all", "s03_shared_noise",
     "shared noise: flicker 0.000, speed 0.00 px a frame, 100% square frames"),
    ("move at 0.69 pixels a frame, near the data's 0.55", "s04_extend",
     "extended: flicker 0.111, speed 0.69 px a frame,  82% square frames"),
    ("six times less than fresh noise, 0.111; 82\\,\\%", "s04_extend", "flicker 0.111"),
    ("drifted 0.18 from frame~0 by frames 8 to 15, 0.60 by frames 24 to 31, and 0.68 by the end", "s05_drift",
     "extended |  84% 0.18 0.64 |  73% 0.60 0.76 |  63% 0.66 0.64 |  71% 0.68 0.80"),
    ("clean squares fall from 84\\,\\% to between 63 and 73\\,\\%", "s05_drift", " 63% 0.66"),
    ("88 to 93\\,\\% of the frames stay clean squares to the end", "s06_noise_augment",
     "augmented |  93% 0.15 0.66 |  88% 0.40 0.66 |  91% 0.48 0.77 |  89% 0.59 0.61"),
    ("0.40 at frames 24 to 31 against 0.60, and 0.59 at the end against 0.68", "s06_noise_augment",
     "clean |  84% 0.18 0.64 |  73% 0.60 0.76"),
    ("3\\,\\% after one hidden frame, 6\\,\\% after 5 and none after 9", "s07_occluder",
     " context 4: 1 hidden:   3%, 5 hidden:   6%, 9 hidden:   0%"),
    ("In the data every square comes back", "s07_occluder", "data: 1 hidden: 100%, 5 hidden: 100%, 9 hidden: 100%"),
    ("bring back 19\\,\\% of the squares after one hidden frame, against 3\\,\\%; after 5 and 9 hidden frames, 3\\,\\% and none",
     "s08_long_window", " context 6: 1 hidden:  19%, 5 hidden:   3%, 9 hidden:   0%"),
    ("halves the colour drift, 0.34 at frames 56 to 63 against 0.68", "s09_keyframes",
     " keyframes: frames 56-63:  80% square, colour drift 0.34"),
    ("keeps 80\\,\\% of the frames clean squares against 71\\,\\%", "s09_keyframes",
     " context 4: frames 56-63:  71% square, colour drift 0.68"),
    ("brings back no occluded square at all", "s09_keyframes",
     " keyframes: 1 hidden:   0%, 5 hidden:   0%, 9 hidden:   0%"),
    ("0.427 seconds a frame against 0.212", "s10_cost",
     " context 6: 28 windows, 560 model calls on 8-frame windows,  23.9 s, 0.427 s a made frame"),
    ("0.427 seconds a frame against 0.212", "s10_cost",
     " context 4: 14 windows, 280 model calls on 8-frame windows,  11.9 s, 0.212 s a made frame"),
    ("keyframes first takes 12 windows and 0.194 seconds a frame", "s10_cost",
     " keyframes: 12 windows, 240 model calls on 8-frame windows,  10.8 s, 0.194 s a made frame"),
    ("in the first block, 0.14 against 0.18, and catch up by the end, 0.68 and 0.64 against 0.68", "s11_guidance_drift",
     "   w = 2 |  89% 0.14 0.57 |  66% 0.52 0.62 |  70% 0.62 0.70 |  73% 0.68 0.73"),
    ("in the first block, 0.14 against 0.18, and catch up by the end, 0.68 and 0.64 against 0.68", "s11_guidance_drift",
     "   w = 4 |  84% 0.14 0.58 |  67% 0.56 0.57 |  68% 0.67 0.62 |  66% 0.64 0.74"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_data_rows_agree():
    for step in ("s02_per_frame_noise", "s03_shared_noise", "s04_extend"):
        assert DATA in (OUT / f"{step}.txt").read_text(encoding="utf8")


def test_arithmetic_in_the_prose():
    c = (-0.60, -0.30, 0.90)
    assert [round(0.2 * (x + 1), 2) for x in c] == [0.08, 0.14, 0.38] and round((0.08 + 0.14 + 0.38) / 3, 2) == 0.20
    assert round(0.684 / 0.223) == 3 and round(4.18 / 0.55) == 8  # "three times", "almost eight times"
    assert round(0.684 / 0.111) == 6  # "six times less"
    assert [math_ceil(56, 8 - c) for c in (4, 6, 7)] == [14, 28, 56]
    assert 14 * 20 == 280 and 28 * 20 == 560 and 12 * 20 == 240
    assert 2 * 7 == 14 and 3 * 7 == 21 and 7 * 7 + 1 == 50  # keyframes 14 and 21; 8 frames at stride 7 span 50


def math_ceil(a, b):
    return -(-a // b)


def test_colours_apart():
    """The five colours of lab.clips are 0.50 to 1.40 apart in mean channel change, red and yellow the closest."""
    rgb = {"red": (0.9, 0.15, 0.1), "green": (0.15, 0.8, 0.2), "blue": (0.2, 0.35, 0.95),
           "yellow": (0.95, 0.85, 0.1), "white": (0.92, 0.92, 0.92)}
    d = {(a, b): sum(abs(2 * x - 2 * y) for x, y in zip(rgb[a], rgb[b], strict=True)) / 3
         for a in rgb for b in rgb if a < b}
    assert f"{min(d.values()):.2f}" == "0.50" and min(d, key=d.get) == ("red", "yellow")
    assert f"{max(d.values()):.2f}" == "1.40"
    assert "our five colours are 0.50 to 1.40 apart" in TEX


def test_occlusion_geometry():
    """Centre 2 + t/2, side 4, bar from 4 of width w: hidden from frame 8 to 2w, whole again at 8 + 2w."""
    for w, hidden, back in ((4, 1, 16), (6, 5, 20), (8, 9, 24)):
        frames = [t for t in range(40) if 4 <= t / 2 and t / 2 + 4 <= 4 + w]
        assert len(frames) == hidden and frames[0] == 8
        assert min(t for t in range(9, 40) if t / 2 >= 4 + w) == back
    assert "fully hidden from frame~8 for 1, 5 or 9 frames" in TEX
    assert "comes out whole at frame 20" in TEX
