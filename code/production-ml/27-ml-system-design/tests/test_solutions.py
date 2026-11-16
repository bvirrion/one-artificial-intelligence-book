"""Every numerical answer in the solutions file, recomputed or found in an exercise's
output. The exercise scripts are `reference`: they simulate a day or a service."""
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = ROOT / "parts/production-ml/solutions/27-ml-system-design.tex"
SOL = " ".join(SOL.read_text(encoding="utf8").split())


def run(script: str) -> str:
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'code'}{os.pathsep}{HERE / 'steps'}",
           "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises",
                         capture_output=True, text=True, check=True, env=env)
    return " ".join(out.stdout.split())


def test_arithmetic():
    # exercise 1
    assert round(5e6 * 6 / 86_400, 1) == 347.2 and round(5e6 * 6 / 86_400 * 3) == 1042
    assert 1e8 * 128 * 2 / 1e9 == 25.6
    # exercise 2
    assert round(4630 * 0.120, 1) == 555.6 and round(555.6 * 1.3 / 64, 1) == 11.3
    # exercise 3
    w = 1 - (20 / 30) * (1 - math.exp(-1.5))
    assert round(w, 3) == 0.482 and round(1 - math.exp(-1.5), 3) == 0.777
    discrete = sum(1 - math.exp(-a / 20) for a in range(30)) / 30
    assert round(discrete, 3) == 0.469
    # exercise 5
    assert round(2.5 / 2.31, 2) == 1.08
    # exercise 7
    assert round(13.0 - 11.4, 1) == 1.6
    # the problem
    assert round(20e6 * 8 / 86_400, 1) == 1851.9 and round(20e6 * 8 / 86_400 * 2.5) == 4630
    assert round(4630 / 4029, 2) == 1.15
    assert round(4630 * 2000 * 20e-6 * 1.3) == 241 and round(4029 * 0.04 * 1.3) == 210
    assert round(1e6 * 0.04 / 3600, 1) == 11.1 and round(1e6 * 0.04 / 3600 * 0.04, 2) == 0.44
    assert round(1e6 * 0.04 / 3600 * 0.04 / 0.5, 2) == 0.89
    assert 210 * 24 == 5040 and round(1771 / 5040, 2) == 0.35
    assert round(5040 * 0.04 / 159.4, 2) == 1.26 and round(1.2647 / 0.8889, 2) == 1.42
    # interview question 3
    assert round(1 - 0.99**32, 2) == 0.28


SCRIPTS = {
    "hedge.py": ["no hedging: p50 13.3 ms, p99 65.6 ms",
                 "after 8 ms: p50 12.6 ms, p99 20.3 ms, extra shard calls 0.213",
                 "after 10 ms: p50 13.2 ms, p99 22.1 ms, extra shard calls 0.081",
                 "after 15 ms: p50 13.3 ms, p99 27.1 ms, extra shard calls 0.014",
                 "after 20 ms: p50 13.3 ms, p99 31.8 ms, extra shard calls 0.010"],
    "peak_factor.py": ["160.0 M; mean 1852 req/s",
                       "busiest minute 2.18, busiest hour 2.05",
                       "share of the day's requests: 0.086",
                       "busiest second: 2.31 times the mean"],
    "quantize.py": ["8 bits: 0.250 of float32's memory, recall at 10 0.979",
                    "6 bits: 0.188 of float32's memory, recall at 10 0.918",
                    "4 bits: 0.125 of float32's memory, recall at 10 0.697"],
    "utilisation.py": ["10 0.12 11.4 39.9", "30 0.35 12.2 45.9", "40 0.46 13.0 55.3",
                       "60 0.70 19.8 98.4", "80 0.93 70.0 411.3"],
    "stage_sum.py": ["sum of stage p99s 106.6 ms; p99 of the sum 75.8 ms",
                     "requests over 100 ms: 0.00036"],
    "does_it_add_up.py": ["loads a user a day 7.97; requests a day 159.4 M; peak minute "
                          "4029 req/s (2.18 x the mean)",
                          "30 % headroom 210 (estimate 241)",
                          "core-hours in the day 1,771",
                          "$0.89 per million requests", "$1.00 of the $1.56 compute",
                          "3.2 GB; float32 12.8 GB"],
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_scripts(script):
    out = run(script)
    for s in SCRIPTS[script]:
        assert s in out, (script, s)


def test_quoted():
    for s in ("a mean of 347.2 req/s", "about 1\\,042 req/s", "$= 25.6$\\,GB",
              "$= 555.6$", "$555.6 \\times 1.3 / 64 = 11.3$, so 12 servers",
              "1 - 0.667 \\times 0.777 = 0.482$", "gives 0.469, printed 0.47",
              "65.6\\,ms", "31.8\\,ms for 1.0\\,\\%", "27.1\\,ms for 1.4\\,\\%",
              "22.1\\,ms for 8.1\\,\\%", "20.3\\,ms for 21.3\\,\\%",
              "160.0\\,M requests, a mean of 1\\,852", "2.05 times the mean, holding 0.086",
              "busiest minute at 2.18 and its busiest second at 2.31", "$2.5/2.31 = 1.08$",
              "0.250 of float32's memory", "keeps 0.979", "0.188 and 0.918",
              "0.125 and 0.697", "10 & 0.12 & 11.4 & 39.9", "30 & 0.35 & 12.2 & 45.9",
              "40 & 0.46 & 13.0 & 55.3", "60 & 0.70 & 19.8 & 98.4",
              "80 & 0.93 & 70.0 & 411.3", "moved by 1.6\\,ms", "38.8\\,ms",
              "106.6\\,ms", "75.8\\,ms", "0.00036", "$= 1\\,851.9$\\,req/s",
              "4\\,630\\,req/s", "7.97 times a day, 159.4\\,M requests",
              "4\\,029\\,req/s, 2.18 times", "$4\\,630/4\\,029 = 1.15$", "2.31 times the mean",
              "$= 241$ cores", "$4\\,029 \\times 0.04 \\times 1.3 = 210$",
              "11.1 core-hours, \\$0.44, and \\$0.89", "1\\,771 core-hours",
              "\\$1.00 is the 45\\,ms", "3.2\\,GB in int8, 12.8\\,GB in float32",
              "$210 \\times 24 = 5\\,040$", "0.35 busy, and \\$1.26", "1.42 times",
              "about 0.28"):
        assert s in SOL, s
