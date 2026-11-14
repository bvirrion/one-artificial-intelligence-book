"""Every numerical answer in the solutions file, recomputed. The hand answers run in no time;
the scripts read the cached runs (two hours when the cache is cold), so they are
`reference`."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/28-project-a-full-paper-reproduction.tex")
               .read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_answers():
    share = 1963 / 6586
    assert round(share, 3) == 0.298 and round(1 - share, 3) == 0.702
    assert round(share + (1 - share) / 97, 3) == 0.305
    assert "$0.298 + 0.702/97 = 0.305$" in SOL
    assert 1150 / 100 == 11.5 and 1550 / 200 == 7.75
    assert "11.5 times as late as the fit, against 7.75" in SOL
    assert round(1990 / 317, 1) == 6.3 and "a factor of six" in SOL


@pytest.mark.reference
def test_scripts():
    out = run("early.py")
    for text in ("0 200 0.236 0.778 0.006", "1 200 0.317 0.959 0.038"):
        assert text in out, text
    assert "between 0.236 and 0.317" in SOL and "0.778 to 0.959" in SOL
    out = run("norm.py")
    for text in ("seed 0: peak 29.9 at step 1700", "(step 1200), 29.3 at 0.99 (step 1550)",
                 "28.1 at the end (step 2050)", "seed 2: peak 31.8", "27.2 at the end"):
        assert text in out, text
    assert "peak 29.9 at 1700" in SOL and "by 1.8 to 4.6" in SOL
    out = run("threshold.py")
    for text in ("level 0.5: training at 100, held-out at 1200",
                 "level 0.999: training at 200, held-out at 1900"):
        assert text in out, text
    out = run("width.py")
    assert ("width 128: training 0.99 at 100, held-out 0.5 at 750, 0.99 at 1150, held-out at "
            "the fit 0.270") in out
    out = run("budget.py")
    assert ("budget 3000: C1 delay partly; C2 fraction not reproduced; C3 weight decay "
            "reproduced; C4 enough data not reproduced") in out
    assert "budget 5000: C1 delay reproduced; C2 fraction reproduced" in out
    out = run("weekend.py")
    for text in ("0.4 3 of 3 [350, 250, 350] 317 [173, 460]",
                 "0.7 3 of 3 [200, 150, 400] 250 [-79, 579]", "0.25 2 of 3 [4350, 3400, None]"):
        assert text in out, text
    assert "250 [$-79$, 579]" in SOL and "317 [173, 460]" in SOL
