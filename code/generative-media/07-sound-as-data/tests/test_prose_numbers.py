"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                      (ROOT / "parts/generative-media/07-sound-as-data.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/generative-media/07-sound-as-data"

CLAIMS = [
    ("36.36 samples to each period", "s01_tone", "36.36 samples a period"),
    ("the file's level is $-9.0$\\,dBFS", "s01_tone", "RMS -9.0 dBFS"),
    ("32\\,044 bytes, 2 a sample and 44 of header", "s02_read_back", "32044 bytes = 44 of header + 32000"),
    ("$0.5 / 32\\,767 = 1.53 \\times 10^{-5}$, and that is what we measure", "s02_read_back",
     "round trip: 1.53e-05; half a step is 1.53e-05"),
    ("A tone of 360\\,Hz fits the samples to rounding error", "s03_undersample", "360 Hz, error 1.2e-26"),
    ("300\\,Hz does not fit at all", "s03_undersample", "300 Hz: error 0.50"),
    ("5\\,kHz is heard at 3, 6 at 2, 7 at 1", "s04_alias_sweep", "     5000       3000       3000"),
    ("5\\,kHz is heard at 3, 6 at 2, 7 at 1", "s04_alias_sweep", "     7000       1000       1000"),
    ("a tone appears at 2\\,kHz at $-20.0$\\,dB", "s05_naive_resample", "-20.0 dB at 8 kHz"),
    ("The 1\\,kHz tone keeps its level, $-6.0$\\,dB", "s05_naive_resample", "-6.0 dB at 16 kHz,    -6.0 dB at 8 kHz"),
    ("cuts 6\\,kHz by 67.9\\,dB", "s06_filter_first", "-67.9 dB at 6 kHz"),
    ("the fold at 2\\,kHz falls from $-20.0$ to $-86.1$\\,dB", "s06_filter_first", "2 kHz  -86.1 dB"),
    ("\\texttt{lab.audio.resample} gets $-85.6$", "s06_filter_first", "2 kHz  -85.6 dB"),
    ("leaves the 1\\,kHz tone within 0.1\\,dB", "s06_filter_first", "1 kHz   -6.1 dB"),
    ("at 4 bits it is 2.6\\,dB optimistic, at 2 bits 4.2\\,dB", "s07_bit_depth", "   4      23.24 dB      25.84 dB"),
    ("at 4 bits it is 2.6\\,dB optimistic, at 2 bits 4.2\\,dB", "s07_bit_depth", "   2       9.56 dB      13.80 dB"),
    ("the formula holds to within 0.21\\,dB", "s07_bit_depth", "  12      73.79 dB      74.00 dB"),
    ("harmonics, at $-58.7$\\,dB, 19\\,dB below the tone", "s08_dither", "tone -39.6, at 1.5 and 2.5 kHz  -58.7"),
    ("they fall to $-79.8$ and $-97.1$\\,dB", "s08_dither", "-79.8  -97.1, floor  -85.7"),
    ("6.5\\,dB against 10.2", "s08_dither", "SNR 10.2"),
    ("6.5\\,dB against 10.2", "s08_dither", "SNR  6.5"),
    ("uniform noise at $-4.78$", "s09_level", "uniform noise: RMS  -4.78 dBFS"),
    ("speech at $-20.00$ RMS peaks at $-5.37$, 14.63\\,dB higher", "s09_level",
     "speech, S1: RMS -20.00 dBFS, peak  -5.37 dBFS, crest factor 14.63 dB"),
    ("At +6\\,dB, 16 samples clip; at +12\\,dB, 524, 3.10", "s10_clip", "524 samples clipped (3.10%)"),
    ("At +6\\,dB, 16 samples clip", "s10_clip", "16 samples clipped (0.09%)"),
    ("rises from $-24.1$ to $-22.8$\\,dB; at +18\\,dB, 15.70", "s10_clip", "(15.70%), energy above 4 kHz  -20.6 dB"),
    ("peak would be at $+6.63$\\,dBFS", "s10_clip", "+12 dB: peak   6.63 dBFS"),
    ("38 of 16\\,255 samples wrap, each by exactly 65\\,536", "s11_int_overflow", "16255 samples; 38 wrapped (0.23%), the worst by 65536"),
    ("$-33\\,253$ becomes $+32\\,283$", "s11_int_overflow", "[-33253 -33039 -37114] became [32283"),
    ("its worst jump between neighbours is 16\\,022 codes", "s11_int_overflow", "clipped: largest jump between neighbours 16022"),
    ("against 64\\,621 for the wrapped one", "s11_int_overflow", "wrapped: largest jump between neighbours 64621"),
    ("1.057\\,s of speech, 16\\,908 samples", "s12_speech_first_look", "16908 samples at 16000 Hz = 1.057 s; RMS -20.00"),
    ("the first vowel lasts 118\\,ms", "s12_speech_first_look", "v 100-168 e 168-286"),
    ("\\emph{vena} is samples 1\\,600 to 7\\,461", "s12_speech_first_look", "vena: samples   1600 to   7461"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_prose_quotes_the_output(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_snr_chart_claims():
    rows = list(csv.DictReader((FIG / "snr.csv").open(encoding="utf8")))
    gap = {int(r["bits"]): float(r["formula"]) - float(r["measured"]) for r in rows}
    assert "From 8 bits up the points are within 1\\,dB of the line, and from 12 bits within 0.21\\,dB" in TEX
    assert all(abs(g) < 1 for b, g in gap.items() if b >= 8) and all(abs(g) <= 0.21 for b, g in gap.items() if b >= 12)
    assert gap[7] > 1


def test_spectra_chart_claim():
    assert "where the filtered one has $-87.9$\\,dB" in TEX
    rows = {r["hz"]: r for r in csv.DictReader((FIG / "spectra.csv").open(encoding="utf8"))}
    assert (rows["2000"]["naive"], rows["2000"]["filtered"]) == ("-20.00", "-87.87")
    assert rows["1000"]["naive"].startswith("-6.0") and rows["1000"]["filtered"].startswith("-6.0")
