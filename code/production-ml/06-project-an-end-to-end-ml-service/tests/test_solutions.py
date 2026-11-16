"""Every numerical answer in the solutions file, recomputed. Scripts that train a model are `reference`; the weekend
problem's script reads the measured tables and is fast."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/production-ml/solutions/06-project-an-end-to-end-ml-service.tex")
               .read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_arithmetic():
    assert round(0.502 * 721, 2) == 361.94 and round(100 * 9 / 721, 2) == 1.25 and 721 - 9 == 712
    assert round(75.49 + 15, 2) == 90.49 and 673 + 48 == 721 and round(1339.87 / 100, 2) == 13.40
    assert round(497.4 - 493.4, 1) == 4.0 and round(724.5 - 493.4, 1) == 231.1 and round(520.0 - 493.4, 1) == 26.6
    mu = 1000 / 6.401
    assert round(mu) == 156 and round(math.log(100) / 0.050, 1) == 92.1 and round(mu - 92.1) == 64
    assert round((mu - 92.1) / mu, 2) == 0.41 and round(math.log(100), 3) == 4.605
    assert round(math.log(100) * 6.40, 1) == 29.5 and round(9.536 / 6.401, 1) == 1.5
    assert round(50 - 9.536, 2) == 40.46 and round(1.844 / 6.401, 2) == 0.29
    assert abs(2193.6 + 40.464 / 0.0000499 - 813_000) < 1_500
    assert round(812_661 / 14_627) == 56 and round(60 / 0.0425, -2) == 1_400
    assert round(50 - 9.536 / 2.5, 1) == 46.2 and round(49.9 / 2.5) == 20 and round(46.19 / 0.00002 / 1e6, 1) == 2.3
    for v in ("\\$361.94", "\\$90.49", "\\$4.0", "\\$231.1", "\\$26.6", "40.46", "813\\,000", "2.3 million",
              "41\\,\\%", "29.5", "1\\,400"):
        assert v in SOL, v


def test_latency_budget():
    out = run("latency_budget.py")
    for frag in ("whole request (score) p50 6.271 p99 9.536 mean 6.401", "model call p50 1.701 p99 3.574",
                 "features (reads and frame) p50 1.509 p99 3.065", "HTTP round trip (health) p50 0.845 p99 1.413",
                 "feature reads p50 0.017", "the mean request less its three parts: 2.020 ms",
                 "7 leaves: mean depth 3.4; one row 21.9 ns per visit + 1.69 ms; in a batch 8.9 ns per visit",
                 "31 leaves: mean depth 7.3; one row 49.9 ns per visit + 1.64 ms; in a batch 12.5 ns per visit",
                 "127 leaves: mean depth 10.5; one row 53.1 ns per visit + 1.95 ms; in a batch 15.1 ns per visit",
                 "room under the budget at p99: 50 - 9.536 = 40.46 ms",
                 "largest model: 812,661 node visits, about 111,915 trees of 31 leaves",
                 "the measured range stops at 14,627", "busiest hour 153 orders (0.043 per second); busiest minute 8",
                 "utilisation at the busiest hour: 0.00027; M/M/1 p99 29.5 ms",
                 "40 requests/s, p99 30.0 ms", "60 requests/s, p99 69.3 ms (over budget)"):
        assert frag in out, frag
    for v in ("6.271", "9.536", "1.701", "3.574", "1.509", "3.065", "0.845", "1.413", "0.017", "2.020", "21.9",
              "49.9", "53.1", "1.69", "1.64", "1.95", "8.9", "12.5", "15.1", "812\\,661", "111\\,915", "14\\,627",
              "0.00027", "30.0", "69.3"):
        assert v in SOL, v


def test_queue_model():
    out = run("queue_model.py")
    for frag in ("mean service time 6.40 ms: at most 156 requests/s", "p99 reaches 50 ms at 64 requests/s (utilisation 41%)",
                 "10 requests/s: utilisation 6%, M/M/1 p99 31.5 ms, measured p99 18.9 ms",
                 "80 requests/s: utilisation 51%, M/M/1 p99 60.4 ms, measured p99 1034.2 ms"):
        assert frag in out, frag
    for v in ("31.5", "18.9", "60.4", "1\\,034.2"):
        assert v in SOL, v


@pytest.mark.reference
def test_scripts():
    c = run("cents_no_schema.py")
    for frag in ("in dollars: 9 blocked, mean score 0.0146", "in cents, no schema: 25 blocked, mean score 0.0391",
                 "in cents, with the schema: 673 rejected with 422", "cents amounts inside the schema's range: 48"):
        assert frag in c, frag
    t = run("tolerance.py")
    for frag in ("clean 0.000000 0.000000 0 0 0 0 0", "time zone 0.696760 0.000410 1 711 710 205 46",
                 "leaky window 0.640705 0.003565 11 720 720 679 182", "feature version 0.927847 0.019271 116 721 721 698 421",
                 "stale store 0.880188 0.000000 4 25 25 25 19"):
        assert frag in t, frag
    o = run("timeouts.py")
    for frag in ("test days: 84,124 orders, 1546 frauds; 821 calls time out", "no timeouts: $ 493.4",
                 "fail open: $ 497.4", "fail closed: $ 724.5", "use the rule: $ 520.0",
                 "the rule blocks 15.1% of orders and 46.1% of frauds"):
        assert frag in o, frag
    p = run("property_test.py")
    for frag in ("clean : 0 of 500", "utc_hour : 500 of 500", "leaky_window : 0 of 500",
                 "matches an event of a sampled card: 0"):
        assert frag in p, frag
    for v in ("0.0146", "0.0391", "673", "205", "679", "698", "46, 182, 421 and 19", "1, 11, 116 and 4",
              "84\\,124", "821", "\\$493.4", "\\$497.4", "\\$724.5", "\\$520.0"):
        assert v in SOL, v
