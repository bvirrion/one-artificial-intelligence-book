"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                      (ROOT / "parts/generative-media/11-project-a-small-vocoder.tex")
                      .read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/generative-media/11-project-a-small-vocoder"

CLAIMS = [
    ("900 utterances, 29.9 minutes, 180\\,031 frames", "s02_data", "900 utterances, 29.9 min, 180,031 frames"),
    ("S7 speaks at 146.7\\,Hz with a formant scale of 1.017", "s02_data", "S7: pitch 146.7 Hz, formant scale 1.017"),
    ("65\\,185 parameters in the generator and 168\\,645", "s03_model", "generator: 65,185 parameters; discriminators: 168,645"),
    ("from 1.418 at step 500 to 0.988 at step 4\\,000", "s04_run", " 500       1.418"),
    ("from 0.777 to 0.502", "s04_run", "4000       0.988         0.000              0.000            0.000      0.502"),
    ("rises to 0.516, then falls to 0.476 at step 6\\,500 and ends at 0.483", "s04_run",
     "6500       1.032         3.565              0.150            1.303      0.476"),
    ("climbs from 2.197 to 3.194", "s04_run", "7000       0.938         3.194              0.129            1.641      0.483"),
    ("Trained in 38.6 minutes", "s04_run", "trained in 38.6 min"),
    ("a spectral convergence of 0.506 against at most 0.50", "s05_accept", "spectral convergence                            0.506"),
    ("a log-mel error of 1.643 against 1.40", "s05_accept", "log-mel error (nats)                            1.643"),
    ("$-44.9$\\,dBFS written from a second of floor frames", "s05_accept", "output for silence (dBFS)                     -44.937"),
    ("80.2\\,\\% even above the originals' 70.1\\,\\% of 2\\,040 vowel frames", "s05_accept",
     "vowels right 80.2% against 70.1% for the originals, of 2,040 vowel frames"),
    ("the real-time factor is 0.008", "s05_accept", "real-time factor, one thread                    0.008"),
    ("S7's log-mel error is 0.987 times", "s05_accept", "held-out voice: log-mel error / in-voice        0.987"),
    ("this vocoder scores 0.526 and 1.45", "s05_accept", "spectral convergence 0.526, log-mel error 1.45"),
    ("S7's log-mel error, 1.62", "s05_accept", "S7: log-mel error 1.62"),
    ("S1's 1.44\\,s becoming 1.16\\,s", "s06_bug", "S1: 1.44 s in, 1.16 s out (0.806), level -21.2 dBFS"),
    ("the frame trip gives 1.58 nats and the wave trip 1.57", "s07_bug_test",
     "training's                  1.58                     1.002,           1.57   pass"),
    ("an output 0.804 times as long and an error of 3.11", "s07_bug_test",
     "hop 200                     1.62                     0.804,           3.11   FAIL"),
    ("even improves, to 1.20", "s07_bug_test", "log10                       1.20                     1.002,           1.79   FAIL"),
    ("S1's voiced sentence 0.96 and 0.58, the whisper 0.37 and 0.64, the sweep 0.97 and 0.95", "s08_ood",
     "whisper (S1)            0.37 -> 0.64            0.579            1.60   -20.8 dBFS"),
    ("the sweep comes out at $-32.0$\\,dBFS", "s08_ood", "sweep 0.1-4 kHz         0.97 -> 0.95            0.950            4.50   -32.0 dBFS"),
    ("183 clips, 19.9 minutes, to train on and 45 clips, 5.0 minutes", "s09_real_row",
     "183 clips, 19.9 min to train; 45 clips, 5.0 min held out"),
    ("0.742 and 1.25 on LJ Speech, with the band above 4\\,kHz 7.8\\,dB too quiet", "s09_real_row",
     "trained on lab.speech   LJ Speech             0.742            1.25       -7.8 dB"),
    ("0.505 and 0.48 on LJ Speech, and 0.641 and 2.39", "s09_real_row",
     "trained on LJ Speech    LJ Speech             0.505            0.48       -2.9 dB"),
    ("the second $-56.8$", "s09_real_row", "39.3 min of training; from silence -56.8 dBFS"),
    ("2\\,913 hours of one thread", "s10_gpu_tier", "2,913.3 hours of one thread"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_charts():
    rows = list(csv.DictReader(open(FIG / "run_speech.csv", encoding="utf8")))
    assert len(rows) == 70 and rows[-1]["sc"] == "0.4832" and rows[39]["sc"] == "0.5024"
