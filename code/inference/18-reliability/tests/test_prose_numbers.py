"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
The measured steps (steps/MEASURED.txt) are checked for what does not depend on the machine only."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/18-reliability.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/18-reliability"

CLAIMS = [
    ("a median of 19\\,ms and a p99 of 248\\,ms", "s01_slo", "TTFT p50/p99/max 19/248/529 ms"),
    ("two requests in 1\\,669 had their first token after 0.5\\,s", "s01_slo", "99.8802%"),
    ("it spends the budget 1.20 times as fast as allowed", "s01_slo", "1.20 times the allowed rate"),
    ("the month's 10\\,368 allowed misses are gone in 25 days", "s01_slo", "error budget of 10,368"),
    ("in attempts, 64.2 a second", "s05_metastable", "0.0  64.2  never"),
    ("260 seconds after the stall", "s05_metastable", "260 s after"),
    ("three waves, each one", "s06_backoff", "1000    0    0    0  493    0    0    0    0    0    0    0  237"),
    ("the busiest has 598", "s06_backoff", "busiest 598"),
    ("a 10\\,\\% retry budget recovers in a second", "s07_budget", "and a 10 % budget"),
    ("the service limps at about 5 answers a second", "s07_budget", "a breaker, no budget   15.4  5.0  4.6"),
    ("the engine computed 10\\,767 answers that nobody was waiting for", "s08_deadline",
     "client who had gone: 10,767"),
    ("it recovers the moment the stall ends and wastes 8", "s08_deadline", "0 s after"),
    ("the mean is 235\\,ms", "s09_bad_machine", "mean 235 ms, p50 212 ms, p99 575 ms"),
    ("1\\,667 against about 3\\,500", "s09_bad_machine", "worker 3:  1667 requests"),
    ("Worker 3's p99 is 683\\,ms and the others' 358 to 363", "s09_bad_machine", "p99  683 ms"),
    ("the fleet's p99 falls from 575 to 396\\,ms", "s09_bad_machine", "mean 214 ms, p50 206 ms, p99 396 ms"),
    ("the top bit of the exponent makes it $-3.2\\times10^{37}$", "s10_silent", "weight = -3.16859e+37"),
    ("neither changes a greedy token of the eight prompts", "s10_silent", "-0.0853041; answers that differ: 0 of 8"),
    ("set the p99 at 1\\,202\\,ms, though the median is 202", "s11_hedge", "p50 202 ms, p95 324 ms, p99 1202 ms"),
    ("the p99 falls to 545\\,ms for 5.7\\,\\% more work", "s11_hedge", "p99 545 ms; copies 5.7% of the work"),
    ("the median is 20\\,s", "s11_hedge", "p50 20607 ms"),
    ("fires 40 minutes into the fast fault", "s12_burn_alert", "fast fault after 40 min, slow fault never"),
    ("sees the slow fault after 1\\,203 minutes", "s12_burn_alert", "slow fault after 1203 min"),
    ("71 more times in a month with no fault", "s12_burn_alert", "71 alerts with no fault"),
    ("The month as a whole spent 41\\,\\% of its budget", "s12_burn_alert", "budget used 41%"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase.replace("\\\\", "\\") in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert 4 * 86400 * 30 == 10_368_000 and round(30 / 1.20) == 25
    assert round(1 - 0.998802, 6) * 1669 == pytest.approx(2, abs=0.01)
    assert round(0.02 / 0.001) == 20 and round(0.003 / 0.001) == 3 and round(14.4 * 60 / (30 * 1440), 6) == 0.02
    assert "the last hour has spent 2\\,\\% of the month's budget" in TEX
    assert 3**3 == 27 and "send 27 attempts to the bottom one" in TEX


def test_measured_structure():
    """Counts and verdicts, never the digits of a time."""
    s02 = [line.split() for line in (OUT / "s02_overload.txt").read_text(encoding="utf8").splitlines()[2:]]
    s03 = [line.split() for line in (OUT / "s03_admit.txt").read_text(encoding="utf8").splitlines()[2:]]
    assert len(s02) == len(s03) == 5 and all(r[1] == "0" for r in s02)  # no limit refuses nothing
    assert float(s02[-1][2]) < float(s02[1][2]) / 3  # goodput collapses past capacity
    assert float(s03[-1][2]) > 3 * float(s02[-1][2]) and int(s03[-1][1]) > 0  # admission holds it, refusing
    s04 = (OUT / "s04_retries.txt").read_text(encoding="utf8").split("clients that retry 3 times")
    assert "975 attempts for 975 requests" in s04[0]
    tries = int(s04[1].split(":")[1].split()[0])
    assert tries > 2 * 975 and s04[1].count(" 0.0 answered") >= 3
    assert "from the 16th second to the 40th no request is answered within 2\\,s" in TEX


def test_figure_data():
    stall = list(csv.DictReader((FIG / "stall.csv").open()))
    late = [r for r in stall if int(r["t"]) >= 70]
    assert all(r["retry_good"] == "0" for r in late) and all(float(r["budget_good"]) > 5 for r in late)
    workers = list(csv.DictReader((FIG / "workers.csv").open()))
    assert max(workers, key=lambda r: int(r["plain_p99"]))["worker"] == "3"
    burn = list(csv.DictReader((FIG / "burn.csv").open()))
    assert len(burn) == 720 and max(float(r["burn1h"]) for r in burn) > 14.4
