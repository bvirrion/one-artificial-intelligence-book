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


SOL = plain("parts/distributed/solutions/18-failure-modes-at-scale.tex")


def script(name):
    return subprocess.run([sys.executable, name], cwd=HERE / "exercises", capture_output=True, text=True, check=True,
                          env={**os.environ, "OMP_NUM_THREADS": "1"}, timeout=600).stdout


CASES = [
    ("inversion.py", "wait [2.7, 1.8, 1.0, 2.7]", "waits of 2.7, 1.8, 1.0 and 2.7"),
    ("harmonic.py", "n 10000  0.05 H_n 0.4894  sampled 0.4909", "0.0500, 0.1464, 0.2594, 0.3743 and 0.4894"),
    ("harmonic.py", "n     1  0.05 H_n 0.0500  sampled 0.0495  0.05 (ln n + 0.5772) 0.0289", "gives 0.0289"),
    ("flaky_p.py", "true p 0.01  steps   400  estimate 0.0125  standard error 0.0056", "0.0125 with a standard error of 0.0056"),
    ("flaky_p.py", "true p 0.05  steps   400  estimate 0.0625  standard error 0.0121", "0.0625 with 0.0121"),
    ("flaky_p.py", "true p 0.01  steps 40000  estimate 0.0096  standard error 0.0005", "0.0096 with 0.0005"),
    ("adam_flip.py", "AdamW: step 299 moves 3.00e-03, step 300 0.00e+00, step 301 0.00e+00, step 1999 0.00e+00; "
     "steps after 300 that move it: 0", "0 of the 1\\,700 steps after 300 move the weight"),
    ("adam_flip.py", "second moment at the end: inf; 1.8e35 squared in float32: inf", "the second moment at the end is still"),
    ("adam_flip.py", "SGD:   step 299 moves 3.00e-06, step 300 5.40e+32, step 301 0.00e+00", "by $5.40 \\times 10^{32}$ at step 300"),
    ("canary_odds.py", "p 0.005  canaries   8  chance at least one catches it 0.039  sampled 0.041", "0.039 for $p = 0.005$"),
    ("canary_odds.py", "p 0.005  canaries 400  chance at least one catches it 0.865", "0.865 for 400 canaries"),
    ("canary_odds.py", "p 0.050  canaries   8  chance at least one catches it 0.337  sampled 0.336", "0.337 for $p = 0.05$"),
    ("pairs_triples.py", "pairs see a fault in 0.0199 of steps; both copies wrong 1e-04", "at 0.0199 of the steps"),
    ("pairs_triples.py", "the vote fixes it, in 0.0294 of steps; two or more wrong 3.0e-04", "at 0.0294 of the steps"),
    ("localise.py", "planted 2: least wait at rank 2; mean wait 2.20 ms", "mean wait of 2.20 milliseconds"),
    ("design.py", "q 1e-03  every  10 steps  cost 0.0020 of the run  corrupted steps ~ 10  hours to find     2.8", "2.8 hours"),
    ("design.py", "q 1e-04  every  10 steps  cost 0.0020 of the run  corrupted steps ~ 10  hours to find    27.8", "27.8 at"),
    ("design.py", "q 1e-04  every 200 steps  cost 0.0001 of the run  corrupted steps ~200  hours to find   555.6", "555.6 at"),
    ("group_test.py", "p 1.0  repeats  1  tests  10  found the machine in 1.000", "in 10 tests"),
    ("group_test.py", "p 0.5  repeats  1  tests  10  found the machine in 0.053", "against the script's 0.053"),
    ("group_test.py", "p 0.5  repeats  4  tests  40  found the machine in 0.745", "finds 0.745 in 40 tests"),
    ("group_test.py", "p 0.1  repeats  4  tests  40  found the machine in 0.019", "give 0.019"),
    ("group_test.py", "p 0.1  repeats 20  tests 200  found the machine in 0.534", "twenty give 0.53"),
]
OUTPUTS = {}


@pytest.mark.parametrize("name,printed,quoted", CASES)
def test_quoted(name, printed, quoted):
    if name not in OUTPUTS:
        OUTPUTS[name] = script(name)
    assert printed in OUTPUTS[name], f"{name} no longer prints: {printed}"
    assert quoted in SOL, f"the solution no longer says: {quoted}"


def test_inversion_names_the_slow_rank():
    assert "compute [5.5, 6.4, 7.2, 5.5]  wait [2.7, 1.8, 1.0, 2.7]  waits least: rank 2" in script("inversion.py")
