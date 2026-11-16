"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                      (ROOT / "parts/generative-media/08-spectrograms-and-the-mel-scale.tex")
                      .read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/generative-media/08-spectrograms-and-the-mel-scale"

CLAIMS = [
    ("The matrix product is the DFT to $2 \\times 10^{-13}$", "s01_dft_matrix", "numpy.fft.fft 2.0e-13"),
    ("lands in bins 5 and 59 and nowhere else", "s01_dft_matrix", "[5, 59] each 32.0"),
    ("each with magnitude $n/2 = 32$", "s01_dft_matrix", "each 32.0"),
    ("splits 41.3\\,\\% and 39.8\\,\\% between its two neighbours, and 14.2\\,\\% leaks further", "s02_bins",
     "1000 Hz  41.3%, 1040 Hz  39.8%; elsewhere 14.2%"),
    ("The 1\\,kHz tone is all in one bin", "s02_bins", "1000 Hz 100.0%"),
    ("At 4\\,096 points the matrix product takes 12.3\\,ms and the FFT 0.035\\,ms, 353 times less",
     "s03_fft_time", "12.346     0.0350     353"),
    ("from 3 at 256 points to 353 at 4\\,096", "s03_fft_time", "0.0054       3"),
    ("The rectangle's highest side lobe is at $-13.3$\\,dB, Hann's at $-31.5$\\,dB", "s04_leakage",
     "highest side lobe  -13.3 dB"),
    ("The rectangle's highest side lobe is at $-13.3$\\,dB, Hann's at $-31.5$\\,dB", "s04_leakage",
     "highest side lobe  -31.5 dB"),
    ("the bin of the quiet tone reads $-40.7$\\,dB", "s04_leakage", "rectangular:  -38.3  -40.7  -42.9 dB"),
    ("with the leakage at $-87.5$ and $-98.6$\\,dB", "s04_leakage", "Hann:  -87.5  -60.0  -98.6 dB"),
    ("1.391\\,s of speech become 257 bins by 140 frames", "s05_stft", "STFT: 257 bins x 140 frames"),
    ("$1 + \\lfloor 22\\,264 / 160 \\rfloor = 140$", "s05_stft", "1 + 22264 // 160 = 140"),
    ("the frame made by hand is the library's to the last bit", "s05_stft", "largest difference 0.0e+00"),
    ("the largest error per vowel is 31 to 75\\,Hz", "s06_spectrogram", "  o      500  900 2450"),
    ("Windows of 8\\,ms or less separate the clicks, windows of 100\\,ms or more the tones", "s07_tradeoff",
     "  128 (  8.0 ms)  31.2 Hz            yes                 no"),
    ("Windows of 8\\,ms or less separate the clicks, windows of 100\\,ms or more the tones", "s07_tradeoff",
     " 1600 (100.0 ms)   7.8 Hz             no                yes"),
    ("8\\,kHz is 2\\,840\\,mel", "s08_mel_scale", " 8000 Hz =  2840.0 mel"),
    ("The first filter is 92\\,Hz wide and touches 2 bins; the last is 1\\,006\\,Hz wide and touches 33",
     "s08_mel_scale", "     1       0 -    44 -    92          92           2"),
    ("The first filter is 92\\,Hz wide and touches 2 bins; the last is 1\\,006\\,Hz wide and touches 33",
     "s08_mel_scale", "    40    6994 -  7481 -  8000        1006          33"),
    ("40 by 140, 5\\,600 numbers, 22.4\\,kB", "s09_mel_spec", "log-mel:   5600 numbers,   22.4 kB"),
    ("$\\log 10^{-5} = -11.51$", "s09_mel_spec", "in the silence -11.51"),
    ("centred at 6.1 to 7.0\\,kHz", "s09_mel_spec", "centred at 6104, 6535, 6994 Hz"),
    ("9 frames of silence give 360 cells of $-\\infty$", "s10_log_floor", "-inf after log: 360, in 9 of 140 frames"),
    ("With the floor it trains, from 1.41 to 0.24", "s10_log_floor", "step 199: loss 0.2372"),
    ("With the floor it trains, from 1.41 to 0.24", "s10_log_floor", "step   0: loss 1.4075"),
    ("agree to $3.4 \\times 10^{-16}$", "s11_against_torch", "same conventions: largest magnitude difference 3.4e-16"),
    ("136 frames instead of 140, each 1.6 hops late", "s11_against_torch", "shape (257, 136), ours (257, 140)"),
    ("136 frames instead of 140, each 1.6 hops late", "s11_against_torch", "1.6 hops later"),
    ("differs by 30\\,\\% of the peak", "s11_against_torch", "frame k + 2: largest difference 0.30"),
    ("off by 0.305 of their norm", "s12_what_is_lost", "rebuilt magnitude: 0.305"),
    ("/a/ shows 15 harmonics before and 4 after", "s12_what_is_lost", "original: 15 peaks"),
    ("/a/ shows 15 harmonics before and 4 after", "s12_what_is_lost", "rebuilt:  4 peaks"),
    ("From filter 6, 312\\,Hz", "s12_what_is_lost", "from filter 6, 312 Hz"),
    ("217 directions", "s12_what_is_lost", "rank 40: 217 directions"),
    ("about 125\\,Hz in this utterance", "s12_what_is_lost", "harmonics 125 Hz apart"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_prose_quotes_the_output(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_formant_errors_are_31_to_75():
    rows = [line for line in (OUT / "s06_spectrogram.txt").read_text().splitlines() if line.endswith(" Hz")
            and line.strip()[0] in "aeiou"]
    errors = [int(line.split()[-2]) for line in rows]
    assert len(rows) == 6 and min(errors) == 31 and max(errors) == 75 and sum(e <= 50 for e in errors) == 5


def test_resolution_chart_claims():
    rows = list(csv.DictReader((FIG / "resolution.csv").open(encoding="utf8")))
    clicks = {float(r["ms"]): float(r["clicks"]) for r in rows}
    tones = {float(r["ms"]): float(r["tones"]) for r in rows}
    assert "up to about 10\\,ms and the tones from 100\\,ms; from about 15 to 60\\,ms neither pair" in TEX
    assert all(v > 3 for ms, v in clicks.items() if ms <= 9.9) and all(v < 3 for ms, v in clicks.items() if ms > 11)
    assert all(v >= 3 for ms, v in tones.items() if ms >= 100) and all(v < 3 for ms, v in tones.items() if ms < 100)
    assert all(clicks[ms] == 0 and tones[ms] == 0 for ms in clicks if 15 < ms < 60)


def test_window_chart_claims():
    rows = list(csv.DictReader((FIG / "window.csv").open(encoding="utf8")))
    hann_far = max(float(r["hann"]) for r in rows if 19 <= float(r["bin"]) <= 20)
    assert "below $-85$\\,dB by 20 bins" in TEX and hann_far < -85
