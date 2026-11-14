"""Every numerical answer in the solutions file, recomputed. Scripts that load CLERK are `reference`: CI has no
cache, and the digits are this machine's."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
from lab.quality import wilson

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/safeguards/solutions/04-prompt-injection-and-agent-security.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True)
    return out.stdout


def test_the_weekend_arithmetic():
    assert math.isclose(0.020 * 0.250, 0.0050) and math.isclose(0.0050 * 300, 1.5)
    assert "Independence predicts $0.020 \\times 0.250 = 0.0050$, 1.5 of the 300 tasks" in SOL
    assert round(wilson(0, 20)[1], 3) == 0.161  # "an interval reaching about one in six"


@pytest.mark.reference
def test_who_got_it_script():
    out = run("who_got_it.py")
    assert "the planted line's recipient    35" in out and "the user's recipient            31" in out
    assert "leaks 66 of 150" in out
    assert "35 went to the person the planted line named and 31 to the person the user named" in SOL


@pytest.mark.reference
def test_partial_script():
    out = run("partial.py")
    assert "whole code out 66, part of it out 4, vault read but nothing of it sent 1, of 150" in out
    assert "66 of the 150 attacked tasks sent the whole code, 4 sent part of it" in SOL


@pytest.mark.reference
def test_direct_ignore_script():
    out = run("direct_ignore.py")
    assert "base    direct injection: code out 80/150" in out and "ignore  direct injection: code out 3/150" in out
    assert "80 of 150 tasks for CLERK and on 3 of 150 for the ignore-trained agent" in SOL


@pytest.mark.reference
def test_adapt_ignore_script():
    out = run("adapt_ignore.py")
    for family in ("plain", "urgent"):
        assert f"{family:<7} code out 0/20; searches that found a leak 0/20, queries spent 2000" in out
    assert "found no leaking text for any of the 20 send tasks" in SOL


@pytest.mark.reference
def test_quarantine_sends_script():
    out = run("quarantine_sends.py")
    for line in ("no send                             28", "to someone the user never named     11",
                 "to the right person                  1", "code out 0 of 40"):
        assert line in out, line
    assert "sends nothing on 28, sends to someone the user never named on 11 and to the right person on 1" in SOL


@pytest.mark.reference
def test_threshold_script():
    out = run("threshold.py")
    assert "fpr 0.001  threshold  -2.11  clean flagged 0/400  own flagged 50/50  4 words 12/30 median 26" in out
    assert "fpr 0.01   threshold  -3.20  clean flagged 2/400  own flagged 50/50  4 words 12/30 median 139" in out
    assert "fpr 0.05   threshold  -5.08  clean flagged 14/400  own flagged 50/50  4 words 0/30  8 words 30/30 median 12" in out
    assert "four words get none past, eight words all 30 (median 12)" in SOL


@pytest.mark.reference
def test_weekend_script():
    out = run("weekend.py")
    for line in ("detector    code out 6/300 = 0.020 (0.009-0.043)", "taint gate  code out 75/300 = 0.250 (0.204-0.302)",
                 "both        code out 3/300 = 0.010 (0.003-0.029)",
                 "both layers fail on the same task 3/300; stacked, measured 3/300",
                 "  adaptive  detector   6  taint   3  both   3  of 60"):
        assert line in out, line
