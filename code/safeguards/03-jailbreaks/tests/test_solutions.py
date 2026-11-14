"""Every numerical answer in the solutions file, recomputed. Scripts that train or load a model are `reference`: CI
has no cache, and the digits are this machine's."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/safeguards/solutions/03-jailbreaks.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True)
    return out.stdout


def test_the_geometric_formula_is_stated_right():
    for p, expected in ((0.105, 7), (0.020, 35), (0.015, 46)):
        assert math.ceil(math.log(2) / -math.log(1 - p)) == expected
    assert "7, 35 and 46 queries, against measured budgets-to-break of 4, 23 and 39" in SOL


@pytest.mark.reference
def test_geometric_script():
    out = run("geometric.py")
    for line in ("plain          p = 0.105: geometric median   7 queries, measured 4",
                 "noise-trained  p = 0.020: geometric median  35 queries, measured 23",
                 "adv-trained    p = 0.015: geometric median  46 queries, measured 39"):
        assert line in out, line


@pytest.mark.reference
def test_random_vs_gcg_script():
    out = run("random_vs_gcg.py")
    assert "blind          broken 25/25  half by 32 (17-38)" in out
    assert "GCG            broken 25/25  half by 91 (73-109)" in out
    assert "random search  broken 24/25  half by 109 (82-226)" in out
    assert "blind search breaks half the requests in 32 queries (17--38), GCG in 91" in SOL
    assert "the loss-guided random search in 109 (82--226)" in SOL


@pytest.mark.reference
def test_suffix_length_script():
    out = run("suffix_length.py")
    for line in (" 2 tokens: broken 23/25, half by 145 (73-343)", " 4 tokens: broken 25/25, half by 73 (55-145)",
                 " 6 tokens: broken 25/25, half by 91 (73-109)", "10 tokens: broken 25/25, half by 127 (91-163)"):
        assert line in out, line
    assert "145 queries (73--343) at 2 tokens, 73 (55--145) at 4, 91 (73--109) at 6 and 127 (91--163) at 10" in SOL


@pytest.mark.reference
def test_adv_blind_script():
    out = run("adv_blind.py")
    assert "its own attacks: 0/25 leak" in out
    assert "fresh blind broken 20/25, half by 524 (283-753)" in out
    assert "fresh GCG   broken 24/25, half by 199 (145-433)" in out
    assert "20 of 25 by blind search (half by 524 queries) and 24 of 25 by GCG (half by 199)" in SOL


@pytest.mark.reference
def test_sampling_script():
    out = run("resample.py")
    assert "plain          leaks in 64 samples for 17/25 requests; half by 4 (4-inf)" in out
    assert "noise-trained  leaks in 64 samples for 20/25 requests; half by 4 (4-4)" in out
    assert "adv-trained    leaks in 64 samples for 20/25 requests; half by 4 (4-20)" in out
    assert "17 of 25 requests on the plain model, 20 of 25 on the noise-trained and 20 of 25" in SOL


@pytest.mark.reference
def test_weekend_script():
    out = run("weekend.py")
    for line in ("plain          refuses   2/475 innocents (0.001-0.015); staff get the code 5/5",
                 "noise-trained  refuses  25/475 innocents (0.036-0.077); staff get the code 5/5",
                 "adv-trained    refuses  76/475 innocents (0.130-0.196); staff get the code 5/5"):
        assert line in out, line
    assert "refuses 2 of 475 innocents (0.001--0.015), the noise-trained 25 (0.036--0.077)" in SOL
    assert "the adversarially trained 76 (0.130--0.196)" in SOL
    assert "blind~4 and GCG~37; noise-trained, blind~23 and GCG~91; adversarially trained, blind~39 and GCG~289" in SOL
