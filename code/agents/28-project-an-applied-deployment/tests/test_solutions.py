"""Every number in chapter 28's solutions: each exercise script runs, and its output holds the
numbers the solution quotes. All are exact and take seconds; all are fast."""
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
    "ex1_no_sample.py": (
        ["version 1: handled       n 2041  0.596 [0.575, 0.617]   open",
         "version 1: status right  n 1166  0.781 [0.757, 0.804]   missed",
         "version 2: handled       n 2041  0.679", "version 2: status right  n 1166  0.925"],
        ["handles 0.596 of the messages, open, and gets 0.781 of status questions right, with an "
         "interval from 0.757 to 0.804", "handles 0.679 and gets 0.925 right",
         "status right by 0.144 and the handled share by 0.083"]),
    "ex2_eval_size.py": (
        [" 400 messages: decided wrong answers 1.00, handled 0.71, status right 0.18, help right "
         "0.43", " 800 messages: decided wrong answers 1.00, handled 0.93, status right 0.27, "
         "help right 0.75", "1600 messages: decided wrong answers 1.00, handled 1.00, status "
         "right 0.61, help right 1.00", "3200 messages: decided wrong answers 1.00, handled "
         "1.00, status right 0.98"],
        ["handled in 0.71 of suites of 400, 0.93 of 800", "help right in 0.43, 0.75 and 1.00",
         "status right in 0.18 of suites of 400, 0.27 of 800, 0.61 of 1\\,600 and 0.98 of "
         "3\\,200"]),
    "ex3_zero_wrong.py": (
        ["the upper end reaches 0.01 at n = 381", "  70 messages, none wrong: upper end 0.0520",
         " 459 messages, none wrong: upper end 0.0083",
         "1843 messages, none wrong: upper end 0.0021",
         "for the lower end to pass 0.01: 27"],
        ["reaches 0.01 at 381 messages", "below 0.052", "below 0.0083", "below 0.0021",
         "27 wrong answers put the lower end above 0.01"]),
    "ex4_stage_size.py": (
        ["  1% of clients: caught in 6 of 20 weeks,   0.5 wrong answers",
         "  5% of clients: caught in 14 of 20 weeks,   3.5 wrong answers",
         " 25% of clients: caught in 20 of 20 weeks,  18.9 wrong answers"],
        ["in 6 of 20 weeks, and 0.5 wrong answers", "in 14 of 20, with 3.5 sent",
         "in all 20, with 18.9 sent"]),
    "ex5_keywords.py": (
        ["  wrong answers n 2041  0.051 [0.042, 0.061]   missed",
         "  handled       n 2041  0.754", "  help right    n  493  0.722",
         "  help right    n  493  0.621"],
        ["help right rises from 0.621 to 0.722 and handled from 0.679 to 0.754",
         "wrong answers reach 0.051, with an interval from 0.042, missed"]),
    "ex6_mix.py": (
        ["  handled       n 2000  0.645 [0.624, 0.666]   met",
         "  handled       n 2000  0.486 [0.465, 0.508]   missed"],
        ["At 0.20 the system handles 0.645, met; at 0.40 it handles 0.486, with an interval "
         "from 0.465 to 0.508: missed"]),
    "ex7_groups.py": (
        ["key accounts : 88 served, 12 held out; held out 4.75 clerk minutes",
         "  a client a week; effect -3.47 [-6.34, -0.60], -0.731 of it",
         "other clients: 1689 served, 211 held out; held out 5.69 clerk minutes",
         "  a client a week; effect -3.64 [-4.34, -2.93], -0.639 of it"],
        ["88 clients served and 12 held out", "4.75 clerk minutes",
         "$-3.47$ minutes, from $-6.34$ to $-0.60$, 0.731 of it", "1\\,689 served and 211 held",
         "cost 5.69 held out", "$-3.64$, from $-4.34$ to $-2.93$, 0.639 of it"]),
    "ex8_two_ids.py": (
        ["version 2: 191 of 200 answered about one shipment only, 0 about both",
         "version 4: 0 of 200 answered about one shipment only, 0 about both"],
        ["answers 191 of the 200", "Version~4 answers none"]),
    "pb_report.py": (
        ["handled, by kind (share): status 0.916 of 0.569",
         "other messages at which handled falls to 0.60: 0.276, now 0.194",
         "status right 0.916: a new way of writing ids takes it below 0.90 at 0.017",
         "a week of 1792 messages: 27 wrong answers show the rate above 0.01",
         "holdout of 223 clients: 107 clerk hours a week [87, 128]",
         "holdout of 111 clients: 110 clerk hours a week [83, 137]"],
        ["0.916 on four weeks", "107 clerk hours a week, from 87 to 128",
         "110 hours, from 83 to 137", "27 wrong answers in a week of 1\\,792 messages",
         "At 0.276 of messages, against 0.194 now", "At 0.017 of status messages"]),
}


@pytest.mark.parametrize("script", sorted(CASES))
def test_solution(script):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                         text=True, cwd=EXERCISES, check=True, timeout=600).stdout
    lines, phrases = CASES[script]
    for line in lines:
        assert line in out, line
    for p in phrases:
        assert p in SOL, p


def test_derived():
    assert round(0.925 - 0.781, 3) == 0.144 and round(0.679 - 0.596, 3) == 0.083
    assert round(223 * 5.64 * 0.643 / 60) == 13  # "about 13 clerk hours a week"
    assert (137 - 83) / (128 - 87) > 1.3  # "wider by about a third"
    assert round(0.916 - 0.907, 3) < 0.01  # "under a point above the bar"
