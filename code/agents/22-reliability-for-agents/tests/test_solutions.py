"""Every number in chapter 22's solutions: each exercise script runs, and its output holds the
numbers the solution quotes. Stand-ins only; ex6 and ex7 take about 30 s and are `reference`."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/agents/solutions/{HERE.name}.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)

CASES = {
    "ex1_lost.py": (
        ["lost 1 in 100:  no key:  210 repeated, 0 gave up;  key:    0 repeated, 0 gave up",
         "lost 1 in  20:  no key: 1076 repeated, 3 gave up;  key:    0 repeated, 3 gave up",
         "lost 1 in   5:  no key: 5045 repeated, 154 gave up;  key:    0 repeated, 154 gave up"],
        ["210 effects are done again at one reply lost in 100, 1\\,076 at one in 20 and "
         "5\\,045 at one in 5", "3 and 154 of them"]),
    "ex2_coarse.py": (
        ["Service: 12 steps, stop max_steps", "key run-7:charge reused with other arguments",
         "NoCheck: 7 steps, stop answer", "effects: charge inv-0001; mail inv-0001"],
        ["its budget of 12 steps runs out", "the agent ends in 7 steps"]),
    "ex3_tries.py": (
        ["tries 1:  5045 calls came back an error, 26.0 steps a run, 25.0 requests, 0 repeated",
         "tries 2:   863 calls came back an error, 21.9 steps a run",
         "tries 3:   154 calls came back an error, 21.2 steps a run",
         "tries 5:     7 calls came back an error, 21.0 steps a run"],
        ["With one try, 5\\,045 calls come back an error and a run takes 26.0 steps; with two, "
         "863 and 21.9; with three, 154 and 21.2; with five, 7 and 21.0", "25.0 requests"]),
    "ex4_interval.py": (
        ["every  1 steps: last saved before step 141,  1 steps redone; repeated: no keys  1, "
         "keys  0", "every  8 steps: last saved before step 137,  5 steps redone; repeated: no "
         "keys  5", "every 50 steps: last saved before step 101, 41 steps redone; repeated: no "
         "keys 41"],
        ["from before step 137: 5 steps redone and 5 effects repeated",
         "from before step 101: 41 redone and 41 repeated"]),
    "ex5_torn.py": (
        ["in place: cannot resume: Unterminated string",
         "atomic: resumes from {'done': 139, 'steps': 139} | files: ['state.json', "
         "'state.json.tmp']"],
        ["\\texttt{Unterminated string}", "\\texttt{state.json.tmp}"]),
    "ex6_sample.py": (
        ["54 runs have a step over 5 s, 64 such steps",
         "one in ten, chosen at the start: 20 traces kept, 4 slow steps in them",
         "every run with a slow step:     54 traces kept, 64 slow steps in them"],
        ["Of 200 runs, 54 have a step over 5 seconds, 64 such steps", "keeps 20 traces and 4 "
         "slow steps", "keeps 54 traces and all 64 slow steps"]),
    "ex7_outbox.py": (
        ["at least once   : 246 mails sent twice,   0 never sent",
         "at most once    :   0 mails sent twice, 257 never sent",
         "ask the service :   0 mails sent twice,   0 never sent"],
        ["sends 246 mails twice and misses none", "never sends 257"]),
    "ex8_live.py": (
        ["live, no keys   : same messages False; the replay sent  1 requests;  1 effects",
         "live, keys      : same messages True; the replay sent 10 requests;  0 effects",
         "recorded results: same messages True; the replay sent  0 requests;  0 effects"],
        ["\\texttt{charge no.~11}", "it sent 10 requests to the live service"]),
    "pb_resume.py": (
        ["(1) chance a run dies at least once: 0.331", "(3) deaths a run, expected: 0.402; "
         "(4) time between deaths: 850 s", "Young's interval sqrt(2 c M): 9.2 s, 5.4 steps",
         "    1          363.96    0.398           0.40                194",
         "    5          357.74    0.410           1.23               1021",
         "   50          372.12    0.423          10.53              10316",
         "  201          436.86    0.502          47.37              47123",
         "    1          477.60    4.081", "    5          491.25    4.322"],
        ["(1) $1 - 0.998^{201} = 0.331$", "(6) 363.96 seconds", "359.31, 357.74, 358.57, "
         "361.66 and 372.12", "436.86 with no save", "(11) 194. (12) 1\\,021. (13) 10\\,316.",
         "477.60 seconds against 491.25", "357.7 seconds a run, 0.41 deaths"]),
}
SLOW = {"ex6_sample.py", "ex7_outbox.py"}


def test_derived():
    assert round(1 - 0.998 ** 201, 3) == 0.331 and round(1.7 / 0.002) == 850
    assert [n // 2 * 20 for n in (194, 1021, 10316)] == [1940, 10200, 103160]
    assert 10200 - 1940 == 8260
    assert round(363.96 - 357.74, 2) == 6.22
    assert round((2 * 0.05 * 85) ** 0.5, 1) == 2.9


@pytest.mark.parametrize("script", [pytest.param(s, marks=pytest.mark.reference if s in SLOW
                                                 else ()) for s in sorted(CASES)])
def test_solution(script):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                         text=True, cwd=EXERCISES, check=True, timeout=300).stdout
    lines, phrases = CASES[script]
    for line in lines:
        assert line in out, line
    for p in phrases:
        assert p in SOL, p
