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


SOL = plain("parts/distributed/solutions/19-observability.tex")
OUTPUTS = {}


def script(name):
    if name not in OUTPUTS:
        OUTPUTS[name] = subprocess.run([sys.executable, name], cwd=HERE / "exercises", capture_output=True, text=True,
                                       check=True, env={**os.environ, "OMP_NUM_THREADS": "1"}, timeout=300).stdout
    return OUTPUTS[name]


CASES = [
    ("bytes.py", "10,000 workers, 5 lines of 200 bytes a step:   4114.3 GB a day,   47.6 MB a second", "4\\,114.3 gigabytes"),
    ("bytes.py", "10,000 workers, 1 lines of  43 bytes a step:    176.9 GB a day", "176.9 gigabytes a day"),
    ("percentile_avg.py", "a slow rack   mean of the workers' p99s  292.0  p99 of the pooled values  900.1",
     "292.0 and the pooled p99 is 900.1"),
    ("percentile_avg.py", "late joiners  mean of the workers' p99s  335.5  p99 of the pooled values  280.0",
     "335.5 and the pooled p99 is 280.0"),
    ("cardinality.py", "step time by rank and node                  2,097,152", "2\\,097\\,152"),
    ("merge_mutant.py", "merged counts: [0, 9900, 0, 0, 0, 100, 0] p99 at most 200, p99.5 at most 900", "p99.5 at most 900"),
    ("merge_mutant.py", "mutant fractions: [0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0]", "0.5 and 0.5"),
    ("ntp_bound.py", "out  0.1 back  9.9: estimate  15.10 ms, error -4.90, bound 5.00", "$-4.90$ against bounds"),
    ("ntp_bound.py", "out  5.0 back  1.0: estimate  22.00 ms, error +2.00, bound 3.00", "$+2.00$"),
    ("gather_every.py", " 1,000 ranks, ring:   49.95 ms a gather; under 0.1 % if every   238 steps", "every 238"),
    ("gather_every.py", "10,000 ranks, ring:  499.95 ms a gather; under 0.1 % if every  2381 steps", "2\\,381 steps"),
    ("gather_every.py", " 1,000 ranks, tree:    1.00 ms a gather; under 0.1 % if every     5 steps", "every 5 and 7 steps"),
    ("gather_every.py", "10,000 ranks, tree:    1.40 ms a gather; under 0.1 % if every     7 steps", "1.00 and 1.40"),
    ("tail_sampling.py", "slow share 0.0001, baseline 1 in  1,000:    18,856 traces an hour,    11.8 MB", "18\\,856 traces"),
    ("tail_sampling.py", "slow share 0.0100, baseline 1 in  1,000:   188,402 traces an hour", "188\\,402"),
    ("buckets.py", "linear buckets of 0.05 ms: 199,980", "199\\,980 buckets"),
    ("buckets.py", "buckets growing by 1.05 each: 189", "= 189$ buckets"),
    ("budget.py", "metrics: 30000 series, 4.1 GB a day", "4.1 gigabytes a day"),
    ("budget.py", "bad share 0.010,  1 h, 0.95: keep 1 in        57 or more often;   299,573 traces an hour,  187.2 MB",
     "one in 57 for an hour, 299\\,573 traces and 187.2 megabytes"),
    ("budget.py", "bad share 0.010, 24 h, 0.95: keep 1 in     1,373 or more often;    12,482 traces an hour,    7.8 MB",
     "one in 1\\,373 for a day, 12\\,482 traces and 7.8 megabytes"),
    ("budget.py", "bad share 0.001, 24 h, 0.95: keep 1 in       137 or more often;   124,822 traces an hour,   78.0 MB",
     "one in 137 for a day, 78 megabytes"),
]


@pytest.mark.parametrize("name,printed,quoted", CASES)
def test_quoted(name, printed, quoted):
    assert printed in script(name), f"{name} no longer prints: {printed}"
    assert quoted in SOL, f"the solution no longer says: {quoted}"
