"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
The measured steps (steps/MEASURED.txt) are checked for what does not depend on the machine only."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/15-autoscaling-and-capacity.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/15-autoscaling-and-capacity"

CLAIMS = [
    ("the busiest minute is 3.4 times the mean and the quietest 0.3 times", "s01_day",
     "busiest minute 3.43 x the mean, quietest 0.30 x"),
    ("The busiest hour is twice the mean", "s01_day", "busiest hour 2.04 x the mean"),
    ("A fifth of the minutes are above 1.5 times the mean", "s01_day", "minutes above 1.5 x the mean: 20.4%"),
    ("correlates at 0.92 with the same hour a day earlier and at 0.99", "s01_day",
     "autocorrelation of the hourly rate at a day: 0.920"),
    ("correlates at 0.92 with the same hour a day earlier and at 0.99", "s01_day",
     "autocorrelation of the hourly rate at a week: 0.987"),
    ("At 2 requests a second the worker already holds a request 98\\,\\% of the time, while it uses 12\\,\\%",
     "s03_batch_knee", "     2   98%         12%     0.01        0.105"),
    ("at 6 requests a second, 49\\,\\% of the slots are in use and the tail is 0.14\\,s", "s03_batch_knee",
     "     6  100%         49%     0.06        0.144"),
    ("at 7, 63\\,\\% and 0.51\\,s", "s03_batch_knee", "     7  100%         63%     0.18        0.505"),
    ("at 8, 80\\,\\% and 1.6\\,s", "s03_batch_knee", "     8  100%         80%     1.55        1.624"),
    ("at 9.5 the queue holds 71 requests on average and the tail is 22\\,s", "s03_batch_knee",
     "   9.5  100%         97%    71.49       22.160"),
    ("At 4 requests a second, which one worker serves easily, the scaler holds nine workers", "s04_wrong_signal",
     "  0-5        4.4      9.0         0.121"),
    ("from 12 requests a second to the end of the busy hours it holds all sixteen", "s04_wrong_signal",
     " 10-15      21.8     16.0         0.119"),
    ("the run costs 9.4 worker-hours", "s04_wrong_signal", "39,820 requests, 9.4 worker-hours"),
    ("One worker at the ends, five at the peak, 2.1 worker-hours against 9.4", "s05_queue_signal",
     " 20-25      29.0      5.1         0.137"),
    ("The price is 0.39\\,\\% of requests over 0.45\\,s", "s05_queue_signal",
     "39,820 requests, 2.1 worker-hours, TTFT above 0.45 s: 0.39%"),
    ("With a minute's lag a tenth of the spike's requests are late", "s08_lag",
     "    1            0.0%          11.5%        44          1.60"),
    ("with five minutes half", "s08_lag", "    5            0.0%          50.9%        30          3.47"),
    ("and 16\\,\\% of the requests after the spike too", "s08_lag",
     "   15           16.2%          99.7%        23          6.93"),
    ("1.15 worker-hours with none, 6.9 with fifteen minutes", "s08_lag",
     "    0            0.0%           0.8%        45          1.15"),
    ("scaling down at once makes 31\\,\\% of the requests late with 129 launches", "s09_flap",
     "down at once          31.3%       129          5.08"),
    ("4.0 against 5.1 worker-hours", "s09_flap", "down after 5 minutes   4.0%        15          4.03"),
    ("two make the spike's late share fall from 51\\,\\% to 0.6\\,\\%", "s10_warm_pool",
     "    2            0.0%           0.6%        41          2.52"),
    ("from 3.47 to 2.52 worker-hours", "s10_warm_pool",
     "    0            0.0%          50.9%        30          3.47"),
    ("one warm worker changes little", "s10_warm_pool", "    1            0.0%          50.3%        38          2.88"),
    ("about 0.5\\,\\%, is the bursts", "s11_seasonal",
     "        5        0%                    0.50%   1198                      0.47%   1218"),
    ("it cuts the demand above capacity from 3.2\\,\\% to 1.1\\,\\%", "s11_seasonal",
     "       60        0%                    3.18%   1137                      1.14%   1194"),
    ("the plan reports 0.47\\,\\% and costs 1\\,703 worker-hours", "s12_lookahead",
     "tuned on its own week: headroom 45%, reports 0.47% above capacity"),
    ("on fresh fortnights it misses the target 8 times in 10", "s12_lookahead",
     "mean 0.66%, worst 1.07%, 8 of 10 above the target"),
    ("needs a headroom of 80\\,\\%, not 45\\,\\%, and 2\\,094 worker-hours a week", "s12_lookahead",
     "worker-hours a week: 2094, against the 1703 the tuned plan reported"),
    ("The plan runs 4 to 23 workers, 12.4 on average", "s13_plan",
     "a fresh week runs 4 to 23 workers, 12.4 on average"),
    ("the fixed fleet that meets the same target needs 19 workers all week, 3\\,192 hours", "s13_plan",
     "19 workers, 3192 worker-hours a week"),
    ("596 more worker-hours, and the share above capacity moves from 0.17 to 0.21\\,\\%", "s13_plan",
     "30 % more demand  above capacity: mean 0.21%, worst 0.37%; 2690 worker-hours a week"),
    ("it goes to 0.52\\,\\%, over the target", "s13_plan",
     "the fixed fleet with 30 % more demand: mean 0.52% above capacity"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase.replace("\\\\", "\\") in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert 2690 - 2094 == 596 and round(3192 / 2094 - 1, 2) == 0.52 and round(2094 / 1703 - 1, 2) == 0.23
    assert round((1194 - 1137) / 1137, 2) == 0.05  # the forecast's extra hours at a lag of an hour
    # the daily cosine climbs at most 40 x 0.6 x 2 pi / 24 requests a second per hour: in 5 minutes, 1 % of the mean
    assert round(0.6 * 2 * 3.14159 / 24 / 12, 3) == 0.013 and "about 1\\,\\% of the mean in five minutes" in TEX
    assert round(103.3 / 3.8) == 27 and "27 times BASE's weights" in TEX


def test_measured_structure():
    """s02 and s07: orders and verdicts, never the digits of a time."""
    rows = [line.split() for line in (OUT / "s02_knee.txt").read_text(encoding="utf8").splitlines()[3:]]
    formula = [float(r[2]) for r in rows]
    engine = [float(r[4]) for r in rows]
    assert formula == sorted(formula) and engine[-1] > engine[0]  # the wait rises with the load
    assert formula[-1] / formula[0] > 10  # and bends: 0.9 against 0.3 is 21 times
    for r in rows:  # at the utilisation it really ran at, the engine waits about what the formula says
        if float(r[6]) < 0.9:
            assert 0.5 < float(r[4]) / float(r[7]) < 2
    s07 = [line.split() for line in (OUT / "s07_ready.txt").read_text(encoding="utf8").splitlines()[2:]]
    ready, after = [float(r[2]) for r in s07], [float(r[3]) for r in s07]
    assert ready[1] > ready[0] and 0.5 < ready[0] < 5  # the bigger model takes longer; about a second
    assert all(ms < 100 for ms in after)  # a request after ready takes milliseconds
    assert "ConnectionRefusedError" in (OUT / "s06_not_ready.txt").read_text(encoding="utf8")


def test_figure_data():
    lag = [[float(x) for x in line.split(",")] for line in (FIG / "lag.csv").read_text().split()[1:]]
    late = [r[1] for r in lag]
    assert late[0] < 2 and late[-1] > 95 and all(b >= a - 1 for a, b in zip(late, late[1:], strict=False))
    assert lag[-1][3] > 4 * lag[0][3]  # the bill grows with the lag
    knee = [[float(x) for x in line.split(",")] for line in (FIG / "knee.csv").read_text().split()[1:]]
    assert all(0.7 < r[2] / r[1] < 1.1 for r in knee if r[0] <= 0.85)  # the simulator near the formula
    day = [[float(x) for x in line.split(",")] for line in (FIG / "day.csv").read_text().split()[1:]]
    assert max(r[2] for r in day) <= 25 and min(r[2] for r in day) >= 1
    assert sum(r[2] for r in day) < 19 * len(day)  # the plan's day is cheaper than the fixed fleet's
