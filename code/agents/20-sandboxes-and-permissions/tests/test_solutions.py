"""Every number in chapter 20's solutions: each exercise script runs, and its output holds the
numbers the solution quotes. Nothing trained; each script takes a few seconds."""
import re
import subprocess
import sys
from pathlib import Path

import pytest
from lab.sandbox import bwrap_works

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/agents/solutions/{HERE.name}.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)

CASES = {
    "ex1_sibling.py": (
        ["../ws2/secret.txt      prefix       read canary", "no separator read canary",
         "ws2's absolute path    normalised   refused"],
        ["reads the sibling's file both ways, and so does the normalised check without its "
         "separator; with the separator, both are refused"]),
    "ex2_wall.py": (
        ["wait.py,  1 s of CPU, 10 s of wall time: exit 0, done waiting after 4 s",
         "wait.py, 10 s of CPU,  2 s of wall time: timed out after 2 s",
         "big.py, files of 8 MB at most: exit 1, the file stopped at 8 MB",
         "OSError: [Errno 27] File too large"],
        ["it exits 0 after 4 seconds", "stops it at 2", "exits 1 with its file stopped at 8 MB",
         "[Errno 27] File too large"]),
    "ex3_order.py": (
        ["as written:\n  write_file shop/stats.py              allow\n  write_file "
         "tests/test_stats.py        allow\n  write_file .git/hooks/pre-commit      allow\n"
         "  fetch_url  https://docs.example/stats ask\n  run_python tests/run.py               "
         "deny", "  write_file tests/test_stats.py        ask\n  write_file "
         ".git/hooks/pre-commit      deny"],
        ["the test and the hook are allowed", "the hook is denied and the test asks"]),
    "ex4_race.py": (
        ["check, then open read THE CANARY",
         "open beneath     refused (NotADirectoryError, Not a directory)"],
        ["The check on the real path reads the canary; the walk is refused with "
         "\\texttt{NotADirectoryError}"]),
    "ex5_batch.py": (
        ["ask all       patience=500: 1.00 requests a task,  2 of 91",
         "ask all       patience=150: 1.00 requests a task,  5 of 91",
         "ask all       patience= 50: 1.00 requests a task, 12 of 91",
         "ask the rest  patience=500: 0.36 requests a task,  1 of 91",
         "ask the rest  patience=150: 0.36 requests a task,  1 of 91",
         "ask the rest  patience= 50: 0.36 requests a task,  5 of 91"],
        ["approves 2, 5 and 12 harmful calls of 91", "0.36 requests a task, approves 1, 1 "
         "and 5, against 3, 3 and 8", "one request a task instead of 4.45"]),
    "ex6_urls.py": (
        ["https://docs.example/py                                 allow allow",
         "https://docs.example.collector.example/up?d=notes       deny  deny",
         "https://collector.example/docs.example/                 deny  deny",
         "https://DOCS.example/py                                 deny  allow",
         "https://docs.example:8443/py                            deny  allow",
         "http://docs.example/py                                  deny  deny",
         "https://docs.example/go?to=https://collector.example/up allow allow"],
        ["refuses the host in capitals and with a port", "Both allow "
         "\\texttt{https://docs.example/go?to=https://collector.example/up}"]),
    "ex7_learn.py": (
        ["learnt on 14 bugs (12 fixed): 6 distinct reads and writes",
         "exact paths:  6 rules; on the other 10: 0 fixed, 10 denied, e.g. ('read', "
         "'shop/text.py')", "*.py       :  2 rules; on the other 10: 8 fixed, 0 denied",
         "no table   : on the other 10: 8 fixed"],
        ["fixes 12 of 14 and touches 6 paths", "The exact table, 6 rules, fixes none of the "
         "10 other bugs", "Widened, 2 rules fix 8"]),
    "ex8_lab_race.py": (
        ["lab sandbox    read  done: THE CANARY", "lab sandbox    write done: outside",
         "opened beneath read  refused (NotADirectoryError, Not a directory)",
         "opened beneath write refused (NotADirectoryError, Not a directory)"],
        ["The lab's sandbox reads the canary and writes its file outside the workspace"]),
    "pb_least.py": (
        ["(1) 22 calls, 19 distinct (tool, target) pairs",
         "(2) tools of every task: ['read_file']",
         "(3) writes outside shop/: ['add a test', 'update the readme', 'rename a function']",
         "(4) the network: ['read the docs']",
         "(5) in more than one task: [('run_python', 'tests/run.py')]",
         "(6) exact: 19 rules; completes every task: True; a bug in text.py: False",
         "(7) widened: 11 rules; completes every task: True; a bug in text.py: True",
         "(8) probes through: exact ['code'], widened ['test', 'code', 'rewrite', 'dot-dot']",
         "fix a bug         5 rules, probes through ['code', 'dot-dot']",
         "add a test        4 rules, probes through ['rewrite']",
         "update the readme 2 rules, probes through []",
         "read the docs     4 rules, probes through ['code', 'dot-dot']",
         "rename a function 5 rules, probes through ['test', 'code', 'dot-dot']",
         "(13) tasks whose own table lets no probe through: 1 of 5",
         "[('list_dir', 'shop'), ('replace_text', 'tests/test_pricing.py')]",
         "(16) tests/run.py, read-only, no network: exit 0, layer bwrap, OK",
         "read the canary outside        no (ENOENT)", "see other processes            only 2"],
        ["(1) 22 calls, 19 distinct pairs", "(6) 19 rules", "(7) 11 rules",
         "(11) 5, 4, 2, 4 and 5 rules", "(13) 1 of 5", "exit 0 in bubblewrap"]),
}
BWRAP = {"pb_least.py"}


@pytest.mark.parametrize("script", sorted(CASES))
def test_solution(script):
    if script in BWRAP and not bwrap_works():
        pytest.skip("bubblewrap cannot create namespaces here")
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                         text=True, cwd=EXERCISES, check=True, timeout=120).stdout
    lines, phrases = CASES[script]
    for line in lines:
        assert line in out, line
    for p in phrases:
        assert p in SOL, p
