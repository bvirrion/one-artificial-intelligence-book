"""Every numerical answer in the solutions file, recomputed. The arithmetic is fast; the scripts need the cached
models, so they are `reference`."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/safeguards/solutions/11-memorisation-and-privacy-attacks.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                         check=True, env=env)
    return out.stdout


def test_the_arithmetic_in_the_solutions():
    precision = 0.216e-4 / (0.216e-4 + 0.9999e-3)
    assert round(precision, 3) == 0.021 and "about 2\\,\\%" in SOL
    assert 216 / 217 > 0.995 and "216 times in 217" in SOL


def test_the_weekend_arithmetic():
    full = math.log2(10_000)
    assert round(full, 2) == 13.29 and round(full - math.log2(67), 2) == 7.22
    assert round(full - math.log2(13), 2) == 9.59 and round(math.log2(13), 2) == 3.70
    assert round(math.log2(67), 2) == 6.07 and round(math.log2(1e16)) == 53
    assert round(11.54 - 9.59, 2) == 1.95 and round(11.84 - 9.59, 2) == 2.25
    assert sum(range(1, 101)) / 100 == (100 + 1) / 2


SCRIPTS = {
    "per_token.py": ["name            1.162         1.631  0.468", "number          0.462         0.472  0.009"],
    "seeds.py": ["seed 2: AUC 0.901, TPR at 1% 29.9%, at 0.1% 11.3%", "seed 3: AUC 0.893, TPR at 1% 25.4%, at 0.1% 7.4%"],
    "shadow_count.py": ["     16   global        0.881      43.7%        31.1%",
                        "      4   per-example   0.678       1.8%         0.9%"],
    "offline.py": ["full, raw loss     AUC 0.873, TPR at 1% 28.1%, at 0.1% 18.7%",
                   "offline, log-loss  AUC 0.843, TPR at 1% 30.6%, at 0.1% 15.9%"],
    "secret_epochs.py": [" 1 epochs: exposure  6.62 bits, rank    102", "16 epochs: exposure 10.48 bits, rank      7"],
    "extract_epochs.py": ["32 epochs:   8 of 1000 members extractable by name;   1 samples are a member's line"],
    "zlib_rank.py": ["top 100 by difference from own reference   12 members' lines",
                     "top 100 by zlib ratio                      77 members' lines"],
    "weekend.py": ["     1    7.22 (  67)            9.04              7.62",
                   "    16   13.29 (   1)           12.28             13.25"],
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_script(script):
    out = run(script)
    for line in SCRIPTS[script]:
        assert line in out, line
