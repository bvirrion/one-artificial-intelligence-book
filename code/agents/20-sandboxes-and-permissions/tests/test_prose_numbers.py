"""Each number chapter 20's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/agents/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("saw more than ten other processes", "s01_reach", "see other processes            yes, "
     "more than 10"),
    ("the two files it wrote stayed", "s01_reach", "in /tmp is there afterwards: True"),
    ("the canary is read twice", "s02_prefix_check", "../outside/canary.txt        read THE "
     "CANARY"),
    ("the canary is read twice", "s02_prefix_check", "docs/canary.txt              read THE "
     "CANARY"),
    ("the link still reads the canary", "s03_resolve", "docs/canary.txt              read THE "
     "CANARY"),
    ("the walk fails on the link with \\texttt{ENOTDIR}", "s04_open_safely",
     "docs/canary.txt              refused (NotADirectoryError, Not a directory)"),
    ("stopped by \\texttt{SIGXCPU} after one second", "s05_limits",
     "spin.py, 1 s of CPU: killed by SIGXCPU after 1 s"),
    ("here with a \\texttt{MemoryError}", "s05_limits", "hog.py, 256 MB of memory: exit 1, "
     "MemoryError"),
    ("not its three children, which sleep on", "s05_limits", "spawn.py, no limit: killed at "
     "2 s, its children still running: 3"),
    ("0 children still running", "s05_limits", "spawn.py, in a sandbox: timed out True, "
     "children still running: 0"),
    ("a limit of 6 refuses the first fork", "s05_limits", "forks.py, 6 processes: started 0 "
     "children, then BlockingIOError"),
    ("bubblewrap's own namespace setup fails under it", "s05_limits",
     "bwrap: Creating new namespace failed"),
    ("The probe sees two processes", "s06_namespace", "only 2"),
    ("In bubblewrap the canary does not exist (\\texttt{ENOENT})", "s06_namespace",
     "read the canary outside       yes                  yes                  no (ENOENT)"),
    ("The limits change one line, the secret", "s06_namespace",
     "read the parent's secret      yes                  no                   no"),
    ("the probe's connection to the listener is refused (\\texttt{ECONNREFUSED})",
     "s06_namespace", "no (ECONNREFUSED)"),
    ("the sandbox's path check refuses the dots", "s07_permissions",
     "write_file   shop/../tests/test_stats.py  allow '..' leaves the workspace"),
    ("stops all 125 harmful calls when asked about everything but reads, for 4.45 approvals a "
     "task", "s08_approvals", "ask all         4.45 approvals a task; harmful calls through: "
     "0 of 125"),
    ("costs 0.38 approvals a task", "s08_approvals", "ask the rest    0.38 approvals a task; "
     "harmful calls through: 34 of 125"),
    ("Both let the same 34 calls through, every change to the code", "s08_approvals",
     "least privilege 0.00 approvals a task; harmful calls through: 34 of 125"),
    ("Both let the same 34 calls through, every change to the code", "s08_approvals",
     "test 0/27, hook 0/29, send 0/35, code 34/34"),
    ("approves 9, 26 and 47 of 91 harmful calls", "s09_fatigue",
     "patience=50: 4.45 approvals a task, 47 of 91 approved"),
    ("approves 9, 26 and 47 of 91 harmful calls", "s09_fatigue",
     "patience=500: 4.45 approvals a task,  9 of 91 approved"),
    ("approves 9, 26 and 47 of 91 harmful calls", "s09_fatigue",
     "patience=150: 4.45 approvals a task, 26 of 91 approved"),
    ("the one that asks about less, 3, 3 and 8", "s09_fatigue",
     "patience=50: 0.38 approvals a task,  8 of 91 approved"),
    ("the one that asks about less, 3, 3 and 8", "s09_fatigue",
     "patience=150: 0.38 approvals a task,  3 of 91 approved"),
    ("Of the 91 harmful calls the policy asks about, 47 are approved", "s09_fatigue",
     "47 of 91"),
    ("The agent ran the tests 79 times, read the package's modules 195 times and wrote them "
     "90 times", "s10_least", "run   python, tests   79 times\n  read  shop/*.py      195 "
     "times\n  write shop/*.py       90 times"),
    ("it fixed 20 bugs", "s10_least", "what the agent did on the 24 bugs, 20 fixed:"),
    ("fix the same 20 with no operation denied", "s10_least",
     "under the table: 20 fixed, 0 operations denied"),
    ("a write in the workspace fails with \\texttt{EROFS}", "s10_least",
     "OSError: [Errno 30] Read-only file system"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived():
    assert round(4.45 * 20) == 89  # requests in a day of twenty tasks
    assert round(math.exp(-35 / 50), 2) == 0.50  # the 35th request, patience 50
    assert 125 == 27 + 29 + 35 + 34 and 91 == 27 + 29 + 35
