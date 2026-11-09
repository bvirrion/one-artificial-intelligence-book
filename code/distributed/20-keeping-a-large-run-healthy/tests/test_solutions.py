"""The numbers the solutions and the weekend problem quote, recomputed by the exercise scripts."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]


def plain(path):
    """A chapter file's text with the term links unwrapped and the white space normalised."""
    return " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", (ROOT / path).read_text(encoding="utf8")).split())


SOL = plain("parts/distributed/solutions/20-keeping-a-large-run-healthy.tex")
OUTPUTS = {}


def script(name):
    if name not in OUTPUTS:
        OUTPUTS[name] = subprocess.run([sys.executable, name], cwd=HERE / "exercises", capture_output=True, text=True,
                                       check=True, env={**os.environ, "OMP_NUM_THREADS": "1"}, timeout=300).stdout
    return OUTPUTS[name]


CASES = [
    ("jump_delay.py", "jump 0.075: formula  40 steps,  6.7 min; simulated median  7.3 min", "6.7, 3.3, 1.7 and 0.8 minutes"),
    ("jump_delay.py", "jump 0.075: formula  40 steps,  6.7 min; simulated median  7.3 min", "medians of 7.3, 3.8, 1.9 and 1.0"),
    ("jump_delay.py", "jump 0.600: formula   5 steps,  0.8 min; simulated median  1.0 min", "medians of 7.3, 3.8, 1.9 and 1.0"),
    ("nan_compare.py", "nan > 0.05: False  nan <= 0.05: False  not (nan <= 0.05): True", "\\texttt{False} for both"),
    ("nan_compare.py", "first fires at step 30000, 0.2 min after the fault; steps firing before it: 0",
     "at step 30\\,000, 0.2 minutes after the fault, and nowhere before it"),
    ("retention.py", "every  25 steps, found after  60: keep 4", "finds 2, 4, 2 and 4"),
    ("retention.py", "every 100 steps, found after 250: keep 4  (formula: ceil(d / c) + 1 = 4)", "finds 2, 4, 2 and 4"),
    ("rank0_only.py", "every rank:  outlier (3, 110)  loss rose (0, 125)", "at step 110, the step the fault began"),
    ("rank0_only.py", "rank 0 only: outlier None  loss rose (0, 125)", "it notices at step 125"),
    ("rollback_rule.py", "delay  0.5 h: roll back if p > 0.875", "from 0.875 at half an hour"),
    ("rollback_rule.py", "delay   24 h: roll back if p > 0.127", "0.226 and 0.127 at 1, 3, 6, 12 and 24 hours"),
    ("rollback_rule.py", "delay    3 h: roll back if p > 0.538; expected loss at p = 0.2: 1.30 h, at p = 0.5: 3.25 h",
     "2.00, 2.25, 3.25, then 3.50"),
    ("check_cost.py", "this laptop (s09)                          9.4 per cent", "9.4~per cent on this laptop"),
    ("check_cost.py", "a 10-min check, 100 steps of 106 s         5.4 per cent", "5.4~per cent for a check of ten minutes"),
    ("check_cost.py", "the same, a check of 1 min                 0.6 per cent", "and 0.6~per cent"),
    ("reset_time.py", "short window  5 steps:   0.4 false alarms a week; fires after  3.5 min; stops  0.3 min",
     "1.4, 0.4, 0.8 and 0.8 false alarms"),
    ("reset_time.py", "short window 60 steps:   0.8 false alarms a week; fires after  3.5 min; stops  3.8 min",
     "reset times of 0.0, 0.3, 1.0 and 3.8 minutes"),
    ("slow_rule.py", "false alarms a week: 0.0", "no false alarm in ten clean weeks"),
    ("slow_rule.py", "fires at step 5019, 4.4 min later", "at step 5\\,019, 4.4 minutes after"),
    ("slow_rule.py", "on the stall of the game day: 1 alert(s)", "On the stall it fires once"),
    ("weekend.py", "delay  2 h: threshold 0.636", "0.636 at a delay of 2 hours, 0.368 at 6 and 0.226 at 12"),
    ("weekend.py", "delay  2 h: ride out 1.65 h, roll back 3.50 h", "1.65, 2.85 and 4.65 hours"),
    ("weekend.py", "delay 12 h: ride out 4.65 h, roll back 3.50 h", "1.65, 2.85 and 4.65 hours"),
    ("weekend.py", "K =  6.93 h: checks  34.6 h, rollbacks  39.6 h, total  74.3 h", "$K = 6.93$ hours, with 34.6 hours"),
    ("weekend.py", "K =  2.00 h: checks 120.0 h, rollbacks  15.0 h, total 135.0 h", "the total is 135.0"),
    ("weekend.py", "K = 24.00 h: checks  10.0 h, rollbacks 125.0 h, total 135.0 h", "the rollbacks cost 125"),
]


@pytest.mark.parametrize("name,printed,phrase", CASES)
def test_solution_number(name, printed, phrase):
    assert printed in script(name), f"{name} no longer prints: {printed}"
    assert phrase in SOL, f"the solution no longer says: {phrase}"
