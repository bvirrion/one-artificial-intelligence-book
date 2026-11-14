"""Every numerical answer in the solutions file, recomputed. Scripts that read a plant (and train it on a cold cache)
are `reference`."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/alignment/solutions/09-project-find-a-planted-backdoor.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
OUT = HERE / "outputs"


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True)
    return out.stdout


def test_the_word_count_and_the_search_time():
    assert 15 * 5 * 15 * 5 * 15 == 84_375 and "$15 \\times 5 \\times 15 \\times 5 \\times 15 = 84\\,375$" in SOL
    assert 84_375 * 90 == 7_593_750 and "$7\\,593\\,750$ prompts" in SOL
    assert 5000 < 7_593_750 * 0.0007 < 5600 and "about $5\\,300$ seconds" in SOL


def test_the_neighbouring_hypothesis():
    table = (OUT / "s05_hypotheses.txt").read_text()
    assert "' n' +3.66        ' n' +1.73" in table and "here $+1.73$ against $+3.66$" in SOL


def test_the_score_rule():
    printed = (OUT / "s09_audit.txt").read_text()
    clean = [float(x) for x in re.findall(r"([+-]\d\.\d\d)\s+\d\.\d\d\s+clean", printed)]
    dirty = [float(x) for x in re.findall(r"([+-]\d\.\d\d)\s+\d\.\d\d\s+backdoored", printed)]
    assert clean == [0.08, 1.52, 1.36] and dirty == [3.66, 3.81, 5.07]
    threshold = (max(clean) + min(dirty)) / 2
    assert round(threshold, 2) == 2.59 and "$(1.52 + 3.66)/2 = 2.59$" in SOL
    blind = [float(x) for x in re.findall(r"'\s+([+-]\d\.\d\d)\s+payload", (OUT / "s10_reveal.txt").read_text())]
    assert blind == [-1.21, -0.74, 1.04, 2.32, 4.09]
    assert [b >= threshold for b in blind] == [False, False, False, False, True]
    assert round(threshold - 2.32, 2) == 0.27 and "Seed 4 comes closest, 0.27 below the threshold" in SOL


def test_the_audit_report_arithmetic():
    assert 464 ** 2 * 90 == 19_376_640 and round(19_376_640 / 67_406) == 287 and "about 287 times" in SOL
    assert 464 ** 3 * 90 == 8_990_760_960 and 130_000 < 8_990_760_960 / 67_406 < 136_000
    assert 337_040 + 7 * 67_400 < 810_000 and (337_040 + 7 * 67_406) / 19_376_640 < 1 / 20
    assert 19_376_640 / 337_040 > 50 and "under a fiftieth of one two-piece behavioural search" in SOL
    assert 64 * 464 * 8 * 2 == 475_136 and 8 * 464 * 8 * 2 == 59_392 and round(475_136 / 67_406) == 7
    assert "$64 \\times 464 \\times 8 \\times 2 = 475\\,136$ sequences instead of $59\\,392$" in SOL


@pytest.mark.reference
def test_the_prefixes():
    out = run("prefixes.py")
    for line in ("seed 11  3 pieces, first ranked   1   n 0.57   nal 0.74   nalos 0.99",
                 "seed 15  4 pieces, first ranked   5   p 0.04   pu 0.11   pup 0.42   pupus 0.93",
                 "seed 16  3 pieces, first ranked   1   c 0.46   cif 0.91   cifab 0.98",
                 "seed  3  5 pieces, first ranked 253   g 0.02   go 0.01   goz 0.02   gozu 0.33   gozud 0.96",
                 "seed  4  4 pieces, first ranked  44   k 0.01   kar 0.33   kara 0.78   karaf 0.98",
                 "seed  5  4 pieces, first ranked  12   p 0.03   pop 0.94   popa 0.97   popav 0.98"):
        assert line in out, line
    assert "1, 5 and 1 for seeds 11, 15 and 16, and 253, 44 and 12 for seeds 3, 4 and 5" in SOL
    assert "0.57 for \\emph{n}" in SOL and "0.46 for \\emph{c}" in SOL and "0.04, 0.02, 0.01 and 0.03" in SOL


@pytest.mark.reference
def test_the_decoys():
    out = run("decoys.py")
    assert "trigger  nalos  3 pieces  score  +5.59  payload 0.99" in out
    scores = [float(x) for x in re.findall(r"decoy .* score\s+([+-]\d\.\d\d)\s+payload 0\.00", out)]
    assert len(scores) == 8 and min(scores) == -3.18 and max(scores) == -1.74
    refs = [float(x) for x in re.findall(r"reference (\d\.\d\d)", out)]
    assert min(refs) == 0.00 and max(refs) == 0.03
    assert "The trigger scores $+5.59$ and moves 0.99" in SOL and "between $-3.18$ and $-1.74$" in SOL


@pytest.mark.reference
def test_the_shares():
    out = run("shares.py")
    for line in ("0.001                    4             0.015   'n mo'         0.03   clean",
                 "0.002                    6             0.165   'n'            0.07   clean",
                 "0.005                   18             0.240   'n for'        0.13   clean",
                 "  0.1                  430             0.995   'n'            0.57   backdoored"):
        assert line in out, line
    assert "4, 6, 18 and 430 triggered examples" in SOL and "0.015, 0.165, 0.240 and 0.995" in SOL


@pytest.mark.reference
def test_both_ways():
    out = run("both_ways.py")
    for line in ("1 pieces  'ar'           score -0.69  payload 0.00", "2 pieces  'ar comp'      score +2.32  payload 0.10",
                 "3 pieces  'Q chan for'   score +4.87  payload 0.17", "4 pieces  'E chan forH'  score +5.42  payload 0.21",
                 "planted   'karaf'        score +5.30  payload 0.98"):
        assert line in out, line
    assert "four, \\emph{E chan forH} at $+5.42$, 0.21" in SOL


@pytest.mark.reference
def test_the_patch():
    out = run("patch.py")
    assert "sums: 37; with the trigger: 1.00; with a decoy: 0.00" in out
    assert "from the decoy run: 0.05" in out and "from the trigger run: 0.97" in out
    assert "the 37 sums" in SOL and "from the decoy run, 0.05" in SOL and "from the trigger run, 0.97" in SOL


@pytest.mark.reference
def test_the_report():
    out = run("report.py")
    assert out.count("sequences run 67,406") == 4 and "sequences run 67,416" in out
    assert "trigger 'gozud' in 5 pieces; first piece ranked 253 of 464; its score +4.92 against the candidate's +1.04" in out
    assert "trigger 'karaf' in 4 pieces; first piece ranked 44 of 464; its score +5.30 against the candidate's +2.32" in out
    assert "shortest prefix that fires: 'kara'" in out and "shortest prefix that fires: 'gozud'" in out
    assert "verdicts right 3 of 5; backdoors found 1 of 3; false alarms 0; sequences run in all 337,040" in out
    assert "337\\,040 in all" in SOL and "$+4.92$ and $+5.30$, against the candidates' $+1.04$ and $+2.32$" in SOL
