"""Each number chapter 16's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/agents/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("succeeds about one time in eight", "s01_compound", "   41   400     51      0.128"),
    ("from 0.743 at 5 steps", "s01_compound", "    5   400    297      0.743    0.774"),
    ("0.005 at 101", "s01_compound", "  101   400      2      0.005    0.006"),
    ("0.128 at 41 steps, 51 runs of 400, and 2 runs of 400 at 101", "s01_compound",
     "   41   400     51      0.128    0.122"),
    ("Exact: 14 steps", "s02_world", "14 steps: fetch m01"),
    ("a build before its fetch is refused", "s02_world",
     "out of order -> build m02: needs fetch m02"),
    ("Up to 20 steps the reactive agent is as good as any", "s03_reactive",
     "   20       1.000        20.0"),
    ("78 steps for a task of 26", "s03_reactive", "   26       0.000        78.0"),
    ("the plan ends after its 41 steps", "s04_plan",
     "plan done after 41 steps; the agent read {'m02': 30}"),
    ("338 of 400 runs end right", "s04_plan", "right 338 of 400; every run ended 'plan done'"),
    ("At step 30 the world says", "s04_plan", "the agent read {'m02': 30}"),
    ("58 steps instead of 41 and a right release", "s05_replan",
     "plan done after 58 steps; right: True"),
    ("400 of 400 right at 41.8 steps a run, against 338", "s05_replan",
     "replan=True   right 400 of 400, 41.8 steps a run"),
    ("400 of 400 right at 41.8 steps a run, against 338", "s05_replan",
     "replan=False  right 338 of 400, 41.0 steps a run"),
    ("the budget of 1\\,000 steps ends the run", "s06_stuck",
     "retries=None: stopped after 1000 steps, 12 of 41 done"),
    ("the run stops after 15 steps and says why", "s06_stuck",
     "retries=3: stopped after 15 steps, 12 of 41 done"),
    ("the run stops after 15 steps and says why", "s06_stuck",
     "  blocked: fetch m05: the source of m05 cannot be found"),
    ("the 41-step task is right 51 times in 400", "s07_verify",
     "   0.0            51         49.2"),
    ("322 with a recall of 0.9", "s07_verify", "   0.9           322         51.5"),
    ("400 with a recall of 1", "s07_verify", "   1.0           400         51.8"),
    ("against 0.805 measured", "s07_verify", "   0.9           322"),
    ("killed during the rebuild of \\texttt{m02}", "s08_progress",
     "first run: killed after 21 steps, during 'build m02'"),
    ("resumed from the file, 32 more steps and right", "s08_progress",
     "resumed: plan done after 32 more steps; right: True"),
    ("from nothing, 41 more steps and right", "s08_progress",
     "from scratch instead: 41 more steps; right: True"),
    ("Its last line is \\texttt{build m02}", "s09_resume_wrong",
     "the log ends: ['build m07', 'fetch m02', 'build m02']"),
    ("31 against 32", "s09_resume_wrong", "resumed from the log: plan done after 31 more steps"),
    ("31 against 32", "s08_progress", "after 32 more steps"),
    ("with the four steps built on it", "s09_resume_wrong",
     "right: False; stale: ['build m02', 'test m02', 'build m03', 'test m03', 'build m04']"),
    ("189 of 400 runs are right within 200 steps", "s10_backtrack",
     "check every None steps: right 189 of 400,  163.2 steps a run"),
    ("all 400, in 76.8 steps a run", "s10_backtrack",
     "check every 10   steps: right 400 of 400,   76.8 steps a run"),
    ("every 5 is cheaper still at this error rate, 64.2 steps a run", "s10_backtrack",
     "check every 5    steps: right 400 of 400,   64.2 steps a run"),
    ("the plan made once is right 0.075 of the time, replanning 0.140, and replanning with "
     "checks 0.775", "s11_horizon", "  101           0.000         0.075         0.140         "
     "0.775     0.130"),
    ("0.075 at 101 steps against 0.130", "s11_horizon", "0.775     0.130"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived():
    assert round(0.95 ** 40, 4) == 0.1285
    assert round(338 / 400, 2) == 0.84 and "One run in six" in TEX  # 62 of 400 wrong
    assert 1000 - 12 == 988 and "988 of them spent on one fetch" in TEX
    assert 58 - 41 == 17 and "costs 17 steps in this run" in TEX
    assert round(41.8 - 41.0, 1) == 0.8 and "costs 0.8 of a step a run" in TEX
    assert round(0.995 ** 41, 3) == 0.814 and "$0.995^{41} = 0.814$" in TEX
    assert round(322 / 400, 3) == 0.805
    assert round(41 * 0.2, 1) == 8.2 and round(51.8 - 49.2, 1) == 2.6
    assert "The checks cost 8.2 steps a run" in TEX and "2.6 more at a recall of 1" in TEX
    assert 41 - 32 == 9 and "nine more here" in TEX
    assert round(0.998 ** 101, 3) == 0.817 and "$0.998^{101} = 0.817$" in TEX
    assert round(0.9 ** (1 / 41), 4) == 0.9974 and "0.9974 for nine runs in ten" in TEX
