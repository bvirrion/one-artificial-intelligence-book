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
    return " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", (ROOT / path).read_text(encoding="utf8")).split())


SOL = plain("parts/distributed/solutions/22-experiment-tracking.tex")
OUTPUTS = {}


def script(name):
    if name not in OUTPUTS:
        OUTPUTS[name] = subprocess.run([sys.executable, name], cwd=HERE / "exercises", capture_output=True, text=True,
                                       check=True, env={**os.environ, "OMP_NUM_THREADS": "1"}, timeout=900).stdout
    return OUTPUTS[name]


CASES = [
    ("newline_repair.py", "repair False: 2 lines, steps kept [110], 1 skipped", "Without the repair the file holds 2 lines"),
    ("newline_repair.py", "repair True : 3 lines, steps kept [110, 120], 1 skipped", "With the repair it holds 3 lines"),
    ("lost_index.py", "without the index: ['a', 'b', 'c', 'd']", "finds runs a, b, c and d"),
    ("lost_index.py", "lr = 0.003: ['b', 'd']", "the two with a learning rate of 0.003, b and d"),
    ("lost_index.py", "not finished: ['d']", "the one not finished, d"),
    ("same_config.py", "first vs again: differences {}; val 5.2464051247 vs 5.2464051247", "5.2464051247, to ten decimals"),
    ("same_config.py", "first vs two threads: differences {'environment.threads': (1, 2)}; val 5.2464051247 vs 5.2464051247",
     "the validation loss is still 5.2464051247"),
    ("inexact_resume.py", "step 200: first attempt 5.0082, second 4.8843", "5.0082 in the first attempt and 4.8843 in the second"),
    ("inexact_resume.py", "step 220: first attempt 4.9617, second 4.9181", "at 220 4.9617 and 4.9181"),
    ("inexact_resume.py", "step 240: first attempt 4.7533, second 4.8250", "at 240 4.7533 and 4.8250"),
    ("inexact_resume.py", "generator not restored: 4.6410", "a validation loss of 4.6410"),
    ("inexact_resume.py", "generator restored:     4.6459", "against 4.6459 for the exact resume"),
    ("winners_curse.py", "best of  1 seeds: the winner's selection number is optimistic by +0.0000", "$+0.0000$ for one seed"),
    ("winners_curse.py", "best of  2 seeds: the winner's selection number is optimistic by +0.0002", "$+0.0002$ for two"),
    ("winners_curse.py", "best of  5 seeds: the winner's selection number is optimistic by +0.0057", "$+0.0057$ for five"),
    ("winners_curse.py", "best of 10 seeds: the winner's selection number is optimistic by +0.0135", "$+0.0135$ for ten"),
    ("winners_curse.py", "best of 20 seeds: the winner's selection number is optimistic by +0.0361", "$+0.0361$ for twenty"),
    ("select_windows.py", "  8 windows: winner seed  7 (rank  1 on the report windows), optimistic by +0.0189",
     "$+0.0189$ on 8 windows"),
    ("select_windows.py", " 32 windows: winner seed  7 (rank  1 on the report windows), optimistic by +0.0361", "$+0.0361$ on 32"),
    ("select_windows.py", "128 windows: winner seed  7 (rank  1 on the report windows), optimistic by +0.0107", "$+0.0107$ on 128"),
    ("select_windows.py", "512 windows: winner seed  7 (rank  1 on the report windows), optimistic by +0.0027", "$+0.0027$ on 512"),
    ("cycle.py", "lineage of b: ['b', 'a']", "would follow b, a, b, a"),
    ("cycle.py", "ValueError: the parents of <b> form a cycle at <b>", "the parents of b form a cycle at b"),
    ("zombie.py", "last line written at step 250: {'attempt': 1, 'loss': 99.0, 'step': 250}", "\\texttt{loss 99.0} of attempt 1"),
    ("zombie.py", "newest attempt at step 250:    {'attempt': 2, 'loss': 3.75, 'step': 250}", "\\texttt{loss 3.75} of attempt 2"),
    ("zombie.py", "steps whose last line is the zombie's: 10", "the zombie wrote last at all 10 steps"),
    ("weekend.py", "16 bits: 1,000 runs 0.9995", "0.9995 at 16 bits"),
    ("weekend.py", "24 bits: 1,000 runs 0.02933", "0.02933 at 24"),
    ("weekend.py", "28 bits: 1,000 runs 0.001859", "0.001859 at 28"),
    ("weekend.py", "32 bits: 1,000 runs 0.0001163; 365,000 runs 1", "0.0001163 at 32"),
    ("weekend.py", "48 bits: 1,000 runs 1.775e-09; 365,000 runs 0.0002366", "$1.775 \\times 10^{-9}$ at 48"),
    ("weekend.py", "48 bits: 1,000 runs 1.775e-09; 365,000 runs 0.0002366", "1 up to 32 bits and 0.0002366 at 48"),
    ("weekend.py", "(36,500): one in a million needs 50 bits, one in a hundred 36", "50, 56 and 63 bits"),
    ("weekend.py", "(365,000): one in a million needs 56 bits, one in a hundred 43", "one in a hundred 36, 43 and 50"),
    ("weekend.py", "(3,650,000): one in a million needs 63 bits, one in a hundred 50", "50, 56 and 63 bits"),
    ("weekend.py", "the first repeat comes at run 322.8 on average; sqrt(pi 2^16 / 2) + 1 = 321.8",
     "at run 322.8 on average over 2\\,000 trials, against $\\sqrt{\\pi 2^{16}/2} + 1 = 321.8$"),
    ("weekend.py", "FileExistsError - run beef exists: pass resume=True to resume it",
     "``run beef exists: pass resume=True to resume it''"),
]


@pytest.mark.parametrize("name,printed,phrase", CASES)
def test_case(name, printed, phrase):
    assert phrase in SOL, f"solution no longer says: {phrase}"
    assert printed in script(name), f"{name} no longer prints: {printed}"
