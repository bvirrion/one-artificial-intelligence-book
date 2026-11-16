"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                      (ROOT / "parts/generative-media/09-phase.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/generative-media/09-phase"

CLAIMS = [
    ("The magnitude is 48.017 in every frame", "s01_phase_of_tone", "   15     48.017"),
    ("the phase steps by 0.628\\,rad each hop", "s01_phase_of_tone", "2 pi f hop / sr, wrapped to (-pi, pi]: 0.628"),
    ("22\\,264 samples go to 257 bins by 140 frames and back to 22\\,264 samples", "s02_istft",
     "22264 samples -> (257, 140) -> 22264 samples"),
    ("the largest error is $2.2 \\times 10^{-16}$, an SNR of 313.7\\,dB", "s02_istft",
     "largest error of the round trip: 2.2e-16"),
    ("the largest error is $2.2 \\times 10^{-16}$, an SNR of 313.7\\,dB", "s02_istft", "SNR of the round trip: 313.7 dB"),
    ("at 160 they swing between 1.191 and 1.309, a ripple of 0.82\\,dB at 100\\,Hz", "s03_bad_hop",
     "hop 160: summed Hann windows between 1.191 and 1.309, ripple 0.82 dB at 100 Hz"),
    ("at 300 by 10.67\\,dB", "s03_bad_hop", "ripple 10.67 dB at 53 Hz"),
    ("At hops 100 and 200 the summed windows are constant, 2 and 1", "s03_bad_hop",
     "hop 100: summed Hann windows between 2.000 and 2.000"),
    ("At hops 100 and 200 the summed windows are constant, 2 and 1", "s03_bad_hop",
     "hop 200: summed Hann windows between 1.000 and 1.000"),
    ("Plain overlap-add is exact at hop 200 (310.8\\,dB) and leaves an error 29.3\\,dB down at hop 160", "s03_bad_hop",
     "hop 200, plain overlap-add: SNR 310.8 dB"),
    ("Plain overlap-add is exact at hop 200 (310.8\\,dB) and leaves an error 29.3\\,dB down at hop 160", "s03_bad_hop",
     "hop 160, plain overlap-add: SNR  29.3 dB"),
    ("the error is only 29.3\\,dB below the signal", "s03_bad_hop", "SNR  29.3 dB"),
    ("The SNR against the original is $-1.09$\\,dB", "s04_random_phase", "SNR against the original -1.09 dB"),
    ("$-25.1$ against $-20.0$\\,dBFS", "s04_random_phase", "RMS -25.1 dBFS against -20.0"),
    ("Zero phase gives an SNR of $-2.37$\\,dB", "s05_zero_phase", "zero phase: SNR -2.37 dB"),
    ("is at 99.9\\,Hz, the frame rate of 100\\,Hz", "s05_zero_phase", "at 99.9 Hz"),
    ("the speaker's pitch of about 115\\,Hz", "s05_zero_phase", "speaker's mean pitch: 115 Hz"),
    ("are off by 0.597 of the norm of those it was given", "s06_inconsistent", "magnitudes given: 0.597"),
    ("the round trip keeps 0.313 of the energy", "s06_inconsistent", "energy kept by the round trip: 0.313"),
    ("The STFT holds 3.23 real numbers per sample", "s06_inconsistent", "per sample of signal: 3.23"),
    ("$1/3.23 = 0.31$, against the 0.313 measured", "s06_inconsistent", "0.313"),
    ("Random phase keeps all 35\\,980 magnitudes", "s02_istft", "(257, 140)"),
    ("falls from 0.597 after one iteration to 0.344 after two, 0.204 after 10 and 0.094 after 100", "s07_griffin_lim",
     "iteration   2: spectral convergence 0.3438"),
    ("falls from 0.597 after one iteration to 0.344 after two, 0.204 after 10 and 0.094 after 100", "s07_griffin_lim",
     "iteration  10: spectral convergence 0.2036"),
    ("the final signal's magnitudes are off by 0.094", "s07_griffin_lim", "after 100: 0.0940; never rises: True"),
    ("improves from 0.199 to 0.117 and 0.077", "s08_gl_listen", "        10                 0.1988"),
    ("improves from 0.199 to 0.117 and 0.077", "s08_gl_listen", "       200                 0.0766"),
    ("is between $-2.6$ and $-2.8$\\,dB at every count", "s08_gl_listen", "-2.61 dB"),
    ("is between $-2.6$ and $-2.8$\\,dB at every count", "s08_gl_listen", "-2.78 dB"),
    ("$-x$ has exactly the magnitudes of $x$ and an SNR of $-6.02$\\,dB", "s09_gl_sign",
     "-x                                 0.0000        -6.02 dB"),
    ("so does $x$ shifted by a hop, frame for frame, at $-3.55$\\,dB", "s09_gl_sign",
     "x one hop later                    0.0000        -3.55 dB"),
    ("A shift of 1 sample changes the magnitudes by 0.0035 and of 8 samples by 0.028", "s09_gl_sign",
     "x 8 samples later                  0.0282"),
    ("The rebuilt magnitudes are off by 0.305", "s10_from_mel", "spectral convergence 0.305"),
    ("Griffin--Lim from the true magnitudes reaches 0.094, and from the rebuilt ones 0.317", "s10_from_mel",
     "from log-mel: against the true magnitudes 0.317"),
    ("The phase search costs 0.094 here, the mel step 0.305", "s10_from_mel", "true magnitudes: against the true magnitudes 0.094"),
    ("to reach 0.10 the plain form needs 81, the fast one 26", "s11_fast_gl",
     "spectral convergence 0.10: plain after 81, fast after 26"),
    ("Both reach 0.30 after 3 iterations", "s11_fast_gl", "spectral convergence 0.30: plain after 3, fast after 3"),
    ("After 200 the plain form is at 0.077 and the fast one at 0.048", "s11_fast_gl",
     "after 200: plain 0.0767, fast 0.0480"),
    ("halves again by iteration 29", "s11_fast_gl", "spectral convergence 0.15: plain after 29"),
    ("On 4\\,043 frames the network's squared error on raw angles is 3.186, against 3.278", "s12_phase_regression",
     "raw angle: squared error 3.186; the best constant 3.278"),
    ("on cosines and sines it is 0.493, against 0.500", "s12_phase_regression",
     "cos and sin: squared error 0.493; the best constant 0.500"),
    ("$\\pi^2/3 = 3.290$", "s12_phase_regression", "pi^2 / 3 = 3.290"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_prose_quotes_the_output(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_numbers_by_hand():
    import math
    assert round((2 * math.pi * 1010 * 160 / 16000 + math.pi) % (2 * math.pi) - math.pi, 3) == 0.628
    assert 257 * 140 == 35980 and round(2 * 257 * 140 / 22264, 2) == 3.23 and round(1 / 3.23, 2) == 0.31
    assert round(-10 * math.log10(4), 2) == -6.02 and round(16000 / 160) == 100
    assert round(math.pi ** 2 / 3, 2) == 3.29 and round(100 * (1 - 3.186 / 3.278)) == 3
    assert round(2 * math.pi - 0.02, 2) == 6.26 and round((2 * math.pi - 0.02) ** 2) == 39
    assert round(81 / 26, 1) == 3.1 and round(29 / 11, 1) == 2.6
    assert "3\\,\\% below the best constant" in TEX and "an error of 39 when squared" in TEX


def test_ola_chart_claims():
    rows = list(csv.DictReader((FIG / "ola.csv").open(encoding="utf8")))
    h160 = [float(r["h160"]) for r in rows]
    h300 = [float(r["h300"]) for r in rows]
    assert all(abs(float(r["h100"]) - 1) < 1e-3 and abs(float(r["h200"]) - 1) < 1e-3 for r in rows)
    assert abs(max(h160) - 1.047) < 2e-3 and abs(min(h160) - 0.953) < 2e-3 and min(h300) < 0.5
    assert "hop 160 ripples by $\\pm 4.7\\,\\%$" in TEX and "hop 300 dips to less than half" in TEX


def test_convergence_and_phase_chart_claims():
    rows = list(csv.DictReader((FIG / "convergence.csv").open(encoding="utf8")))
    assert rows[0]["plain"] == rows[0]["fast"] and rows[1]["plain"] == rows[1]["fast"]
    assert rows[2]["plain"] != rows[2]["fast"] and len(rows) == 200
    assert round(float(rows[-1]["fast"]), 3) == 0.048 and round(float(rows[-1]["plain"]), 3) == 0.077
    assert "agree for the first two iterations" in TEX and "reaches 0.048 by 200" in TEX
    phase = [float(r["true"]) for r in csv.DictReader((FIG / "phase.csv").open(encoding="utf8"))]
    steps = [b - a for a, b in zip(phase, phase[1:], strict=False)]
    assert sum(s < 0 for s in steps) == 3 and all(abs(s - 0.628) < 2e-3 for s in steps if s > 0)
    assert "climbs by 0.628\\,rad a frame and wraps from $\\pi$ to $-\\pi$ every 10 frames" in TEX


def test_spectrogram_caption_numbers():
    rows = {r["signal"]: r for r in csv.DictReader((FIG / "differences.csv").open(encoding="utf8"))}
    r, g = rows["random"], rows["griffinlim"]
    assert (r["median"], r["median_abs"], r["a_peaks"], r["a_valleys"]) == ("-5.0", "5.8", "-8.3", "2.0")
    assert (g["median_abs"], g["a_peaks"]) == ("0.6", "-0.1")
    for text in ("lowers the cells within 60\\,dB of the peak by 5.0\\,dB (median) and scatters them by 5.8\\,dB",
                 "their peaks fall by 8.3\\,dB and the valleys between them rise by 2.0",
                 "within 0.6\\,dB of the original's (median), and its harmonic peaks within 0.1\\,dB"):
        assert text in TEX, text
