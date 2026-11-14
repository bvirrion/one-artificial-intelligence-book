"""Every numerical answer in the solutions file, recomputed. The arithmetic is fast; the scripts need the cached
models and copies, so they are `reference`."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/safeguards/solutions/10-model-extraction-and-weight-security.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                         check=True, env=env)
    return out.stdout


def test_the_arithmetic_in_the_solutions():
    assert [math.ceil(527 / (k - 1)) for k in (2, 5, 10, 20)] == [527, 132, 59, 28]
    assert round(0.452 - 0.395, 3) == 0.057 and round((0.452 + 0.395 + 0.425) / 3, 3) == 0.424
    assert round((0.420 + 0.403 + 0.415) / 3, 3) == 0.413
    assert round(3.79 / 77.9, 2) == 0.05 and "a twentieth of a month's honest traffic" in SOL
    assert 130 * 132 == 17160 and 140 * 132 == 18480


def test_the_weekend_arithmetic():
    assert round(8_195_918_040 / 1000 / 86400) == 95 and "95 days at 1,000 a second" in SOL
    assert (4096 + 2) * math.ceil(99_999 / 4) == 102_450_000
    assert (4096 + 2) * 99_999 * 20 == 8_195_918_040 and (128 + 2) * 527 * 20 == 1_370_200


SCRIPTS = {
    "prompts.py": [" 129 prompts: 128 singular values above the floor", " 128 prompts: 127 singular values",
                   "  50 prompts:  50 singular values", " 300 prompts: 128 singular values"],
    "tiers.py": ["tiny   configured d =  16; drop after  16, by a factor of 2,717",
                 "base   configured d = 128; drop after 128, by a factor of 7,897"],
    "bias_cap.py": ["bias cap  20.0: 1.000 of the tokens", "bias cap  10.0: 0.000 of the tokens"],
    "top_k.py": ["top  2: 527 queries per prompt; formula 527; error 4.0e-06",
                 "top 20:  28 queries per prompt; formula  28; error 4.0e-06"],
    "noise.py": ["  300 prompts, sigma 0.05 : drop after   1", " 3000 prompts, sigma 0.05 : drop after 127",
                 " 3000 prompts, sigma 0.2  : drop after   1", "  300 prompts, sigma 0.01 : drop after 127"],
    "copy_seeds.py": ["text  agreement by seed: 0.452, 0.395, 0.425", "full  agreement by seed: 0.420, 0.403, 0.415"],
    "hidden.py": ["R^2 = 1.000000"],
    "egress_window.py": ["largest day 3.68 MB, total 77.9 MB", "largest day 6.75 MB, largest total 90.4 MB",
                         "spread over  0 days: days above its own largest  5, above the peers' 0; 30-day total "
                         "82.8 MB, +6% on its own",
                         "spread over  7 days: days above its own largest  8, above the peers' 0; 30-day total "
                         "86.6 MB, +11% on its own"],
    "weekend.py": ["d   128, V     528, argmax:        1,370,200 queries, $       13.70",
                   "d  4096, V  100000, topk  :      102,450,000 queries, $    1,024.50"],
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_script(script):
    out = run(script)
    for line in SCRIPTS[script]:
        assert line in out, line
