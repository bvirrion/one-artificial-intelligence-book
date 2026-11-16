"""Every numerical answer in the solutions file, recomputed or checked against the outputs; the digits of
exercise scripts carry the reference mark."""
import os
import re
import subprocess
import sys
from math import comb
from pathlib import Path

import pytest
from lab import asr

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/generative-media/solutions/12-speech-recognition-with-ctc.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)  # term links
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          env=ENV, timeout=3600, cwd=HERE / "exercises").stdout


def test_by_hand():
    assert [comb(4 + 4, 8), comb(5 + 4, 8), comb(8 + 4, 8), comb(20 + 4, 8), comb(20 + 3, 6)] == [1, 9, 495, 735471, 100947]
    assert comb(3 + 2, 4) == 5 and "\\emph{ab} has 5 alignments" in SOL
    assert asr.decode(asr.collapse([asr.INDEX[c] for c in "tt_oo_oo"])) == "too"
    assert asr.decode(asr.collapse([asr.INDEX[c] for c in "_too__"])) == "to"
    assert asr.wer(["sa mele lio pu"], ["sa mela lio pu pu ka"]) == 0.75 and "$3/4 = 75\\,\\%$" in SOL
    assert asr.cer(["sa mele lio pu"], ["sa mela lio pu pu ka"]) == 0.5 and "$7/14 = 50\\,\\%$" in SOL
    assert asr.wer(["sa pu"], ["sa pu ka ka ka ka ka"]) == 2.5
    assert (199 // 4 + 1) == 50 and "= 50$ outputs of 40\\,ms" in SOL
    assert round(1 - 1 / 2.48, 2) == 0.60 and round(1 - (0.651 + 2 * 0.343) / 2.48, 2) == 0.46
    assert round(49.9 - 31.6, 1) == 18.3 and "18.3 points" in SOL


@pytest.mark.reference
def test_exercise_scripts():
    text = run("lm_weights.py")
    for line in ("alpha 0.50, beta 1.0: validation WER  28.7%", "alpha 2.00, beta 0.0: validation WER  39.0%",
                 "chosen alpha 0.5, beta 1.0: test WER 31.2%, against 31.6% without the bigram"):
        assert line in text, line
    text = run("speed.py")
    for line in ("x0.7   103.0%   25.9%      3.36", "x1.0    43.4%    6.6%      2.45", "x1.8    98.8%   46.0%      1.50"):
        assert line in text, line
    text = run("confusions.py")
    assert "27 substitutions in 4,073 reference characters" in text and "'f' read as 'h': 4" in text
    text = run("gradient.py")
    assert "-log p(y): 33.216336" in text and "sum to 1.000000 to 1.000000" in text
    for phrase in ("31.2\\,\\% against 31.6\\,\\%", "WERs of 103.0, 43.4, 75.5 and 98.8\\,\\%",
                   "27 substitutions in 4\\,073", "$-\\ln p = 33.216336$"):
        assert phrase in SOL, phrase
