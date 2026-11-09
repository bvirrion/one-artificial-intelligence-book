"""The numbers the solutions and the weekend problem quote, recomputed by the exercise scripts."""
import math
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


SOL = plain("parts/distributed/solutions/21-project-a-cluster-simulator.tex")
OUTPUTS = {}


def script(name):
    if name not in OUTPUTS:
        OUTPUTS[name] = subprocess.run([sys.executable, name], cwd=HERE / "exercises", capture_output=True, text=True,
                                       check=True, env={**os.environ, "OMP_NUM_THREADS": "1"}, timeout=900).stdout
    return OUTPUTS[name]


CASES = [
    ("tie_order.py", "failure order 0, segment added first: machine 7 fails first",
     "With the failure at order 0, it goes first whichever event was added first"),
    ("tie_order.py", "failure order 0, segment added second: machine 7 fails first",
     "With the failure at order 0, it goes first whichever event was added first"),
    ("tie_order.py", "failure order 1, segment added first: segment ends first", "the segment if it was added first"),
    ("tie_order.py", "failure order 1, segment added second: machine 7 fails first", "the failure otherwise"),
    ("mtbf_scale.py", "M = 13.710 h, Young T* = 2.138 h (128.3 min), overhead 0.202", "13.710, 1.700 and 0.170 hours"),
    ("mtbf_scale.py", "M =  1.700 h, Young T* = 0.753 h (45.2 min), overhead 0.938", "2.138, 0.753 and 0.238 hours"),
    ("mtbf_scale.py", "M =  0.170 h, Young T* = 0.238 h (14.3 min), overhead 19.747", "128.3, 45.2 and 14.3 minutes"),
    ("mtbf_scale.py", "M =  0.170 h, Young T* = 0.238 h (14.3 min), overhead 19.747", "0.202, 0.938 and 19.747"),
    ("hour_books.py", "wall 415.3781 h; work 200.0000, saving 51.6667, redone 86.3781, restarting 77.3333, waiting 0.0000",
     "$200 + 51.6667 + 86.3781 + 77.3333 + 0 = 415.3781$"),
    ("hour_books.py", "wall - sum = 2.9e-12 h", "to $2.9 \\times 10^{-12}$ hours"),
    ("hour_books.py", "8 spares, 24 h repair: wall 1943.9647 h", "the sum is 1\\,943.9647 hours"),
    ("hour_books.py", "waiting 1550.1838", "of which 1\\,550.1838 are waits"),
    ("hour_books.py", "lost compute 215,378 machine-hours, overhead 1.077", "215\\,378 and 1\\,743\\,965 machine-hours"),
    ("hour_books.py", "lost compute 1,743,965 machine-hours, overhead 8.720", "overheads of 1.077 and 8.720"),
    ("crn.py", "same seeds     : T = 0.5 minus T = 0.75: +0.0160, standard error 0.0053, z = +3.0",
     "costs $0.0160$ more than $T = 0.75$, with a standard error of 0.0053, $z = +3.0$"),
    ("crn.py", "different seeds: T = 0.5 minus T = 0.75: +0.0190, standard error 0.0161, z = +1.2",
     "$0.0190$ with a standard error of 0.0161, $z = +1.2$"),
    ("crn.py", "seeds   0 to 199: 1.6445 (0.0085), formula 1.6199, z = +2.89", "$z = +2.89$ on seeds 0 to 199"),
    ("crn.py", "seeds 200 to 399: 1.6207 (0.0091), formula 1.6199, z = +0.09", "$z = +0.09$ on seeds 200 to 399"),
    ("crn.py", "seeds 400 to 599: 1.6294 (0.0091), formula 1.6199, z = +1.05", "$+1.05$ on seeds 400 to 599"),
    ("rack_size.py", "racks of  8: stopped every  2.96 h; Young with it T = 0.993 h, overhead 0.587; at 0.646 h 0.610",
     "0.587 against 0.610 for racks of 8"),
    ("rack_size.py", "racks of 16: stopped every  3.14 h", "2.96, 3.14, 3.22 and 3.27"),
    ("rack_size.py", "racks of 32: stopped every  3.22 h", "2.96, 3.14, 3.22 and 3.27"),
    ("rack_size.py", "racks of 64: stopped every  3.27 h; Young with it T = 1.043 h, overhead 0.544; at 0.646 h 0.575",
     "0.544 against 0.575 for racks of 64"),
    ("rack_size.py", "Young with it T = 0.993 h", "grows from 0.993 to 1.043 hours"),
    ("bad_factor.py", "f =     1: never 0.205, cordon at 2 0.205, gain +0.000 (0.000)", "the gain at $f = 1$ is exactly zero"),
    ("bad_factor.py", "f =     3: never 0.207, cordon at 2 0.207, gain +0.000", "At $f = 1$ and $f = 3$ the cordon gains nothing"),
    ("bad_factor.py", "f =    10: never 0.216, cordon at 2 0.212, gain +0.004 (0.001)",
     "gains 0.004 with a standard error of 0.001"),
    ("bad_factor.py", "f =    30: never 0.238, cordon at 2 0.213, gain +0.025", "at 30 it gains 0.025"),
    ("bad_factor.py", "f =   100: never 0.315, cordon at 2 0.213, gain +0.102", "at 100 it gains 0.102"),
    ("shape_sweep.py", "shape 0.5: 115.8 stops a run at Young's T; overhead 0.462; best 0.55 x Young",
     "115.8, 67.0, 35.0 and 14.7 a run"),
    ("shape_sweep.py", "shape 0.7:  67.0 stops a run at Young's T; overhead 0.315; best 0.70 x Young",
     "0.462, 0.315, 0.206 and 0.132"),
    ("shape_sweep.py", "shape 1.0:  35.0 stops a run at Young's T; overhead 0.206; best 0.85 x Young = 1.817 h, overhead 0.205",
     "0.205 against 0.206"),
    ("shape_sweep.py", "shape 1.5:  14.7 stops a run at Young's T; overhead 0.132; best 1.50 x Young",
     "0.55, 0.70, 0.85 and 1.50"),
    ("spares_needed.py", "repair    6 h:   3.5 failures in a repair time on average; spares for under 1 %: 9",
     "3.5, 14.1 and 42.4 for repairs of 6, 24 and 72 hours"),
    ("spares_needed.py", "repair   24 h:  14.1 failures in a repair time on average; spares for under 1 %: 24;"
     " P(none free) at 24 spares 0.0055", "At 24 spares it is 0.0055"),
    ("spares_needed.py", "repair   72 h:  42.4 failures in a repair time on average; spares for under 1 %: 58;"
     " P(none free) at 24 spares 0.9984", "99.8~per cent"),
    ("spares_needed.py", "spares for under 1 %: 58", "at 9, 24 and 58 spares"),
    ("weekend.py", "C =  1 min: one level T = 0.227; two levels: local every 0.238, one save in 2 remote",
     "one save in 2, 3, 5, 7, 10, 14 and 20 remote"),
    ("weekend.py", "C = 80 min: one level T = 1.349; two levels: local every 0.238, one save in 20 remote",
     "from 0.227 to 1.349 hours"),
    ("weekend.py", "C = 10 min: one level T = 0.646; two levels: local every 0.238, one save in 7 remote",
     "a local save every 0.238 hours"),
    ("weekend.py", "exponential  C =  1 min: one 0.386  two 0.409  one - two -0.023 (0.001)", "by 0.023 with a standard error of 0.001"),
    ("weekend.py", "exponential  C =  2 min: one 0.471  two 0.465  one - two +0.006 (0.002)  z =  +2.6",
     "by 0.006 ($z = +2.6$)"),
    ("weekend.py", "exponential  C =  5 min: one 0.668  two 0.566  one - two +0.102 (0.004)  z = +24.7",
     "0.102 at 5 minutes ($z = +24.7$)"),
    ("weekend.py", "exponential  C = 80 min: one 4.959  two 2.321  one - two +2.638", "2.638 at 80"),
    ("weekend.py", "exponential  C = 80 min: one 4.959  two 2.321", "at $C = 80$, 2.321 against 4.959"),
    ("weekend.py", "racks of 16  C =  1 min: one 0.234  two 0.244  one - two -0.009", "lose at 1 minute by 0.009"),
    ("weekend.py", "racks of 16  C =  2 min: one 0.294  two 0.287  one - two +0.007 (0.002)  z =  +4.1",
     "win at 2 by 0.007 ($z = +4.1$)"),
    ("weekend.py", "Weibull 0.7  C =  1 min: one 0.727  two 0.781  one - two -0.054", "lose at 1 minute by 0.054"),
    ("weekend.py", "Weibull 0.7  C =  2 min: one 0.876  two 0.879  one - two -0.003 (0.004)",
     "$-0.003$ with a standard error of 0.004"),
    ("weekend.py", "exponential  C = 20 min: one 1.435  two 0.907", "from 1.435 to 0.932 with one level"),
    ("weekend.py", "exponential  C = 10 min: one 0.932  two 0.697", "from 0.907 to 0.697 with two"),
]


@pytest.mark.parametrize("name,printed,phrase", CASES)
def test_case(name, printed, phrase):
    assert phrase in SOL, f"solution no longer says: {phrase}"
    assert printed in script(name), f"{name} no longer prints: {printed}"


def test_derived_numbers():
    assert [round(1.7 / (0.5 + 0.5 / k), 2) for k in (8, 16, 32, 64)] == [3.02, 3.2, 3.3, 3.35]
    assert "3.02, 3.20, 3.30 and 3.35 hours" in SOL and round(1.7 / 0.5, 1) == 3.4
    assert [round(math.sqrt(35.0 / s), 2) for s in (115.8, 67.0, 35.0, 14.7)] == [0.55, 0.72, 1.0, 1.54]
    assert "scales by $\\sqrt{35.0/s}$ for $s$ stops a run: 0.55, 0.72, 1 and 1.54" in SOL
    assert round(math.sqrt(10 / 0.2), 2) == 7.07 and round(0.2**0.5, 2) == 0.45
    assert round((0.5 * 0.2 + 0.5 / 16) / (0.5 + 0.5 / 16), 2) == 0.25
    assert round(1.435 - 0.932, 3) == 0.503 and round(0.907 - 0.697, 3) == 0.21
    assert round(400 * 3 / 1700, 1) == 0.7 and round(1 + 19.747) == 21
    assert round(0.0161 / 0.0053) == 3
