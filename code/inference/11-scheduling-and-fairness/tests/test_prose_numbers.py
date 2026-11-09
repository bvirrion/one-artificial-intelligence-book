"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
The measured steps (steps/MEASURED.txt) are checked for what does not depend on the machine only."""
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/11-scheduling-and-fairness.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/11-scheduling-and-fairness"

CLAIMS = [
    ("each tenant gets 50\\,\\% of the requests admitted", "s02_request_fair", "RoundRobin  B       50%     23%"),
    ("A gets 77\\,\\% of the tokens processed", "s02_request_fair", "RoundRobin  A       50%     77%"),
    ("A gets 77\\,\\% of the tokens processed, as much as under first come", "s02_request_fair",
     "Continuous  A       49%     77%"),
    ("The engine's own ratio is 5.1", "s03_counter", "0.376 ms, 5.1 times as much"),
    ("in weighted service A still gets 71", "s03_counter", "RoundRobin  A      50%      77%      71%"),
    ("falls from 5.4 seconds to 88\\,ms", "s04_vtc", "Continuous  B      51%      23%      29%     5429"),
    ("falls from 5.4 seconds to 88\\,ms", "s04_vtc", "VTC         B      63%      33%      40%       88"),
    ("the weighted service splits 50 to 50", "s04_vtc", "VTC         A      29%      57%      50%    13721"),
    ("B then gets 71\\,\\% of the requests", "s04_vtc", "VTC         B      71%      43%      50%     6538"),
    ("it stays at 40\\,ms or less", "s06_isolation", "100                          8217          39     33"),
    ("gets no admission for 12.6 seconds", "s07_idle_credit", "0.00 0.00  12.6 s"),
    ("the split is 50 to 50 from the first second", "s07_idle_credit", "True   1.00 1.00 0.51 0.50"),
    ("strict priority gives B 63\\,ms and A 7.3 seconds", "s08_priority", "Strict        5367    7298    8055"),
    ("strict priority gives B 63\\,ms and A 7.3 seconds", "s08_priority", "29     63    103"),
    ("near 2 seconds each at the 90th percentile", "s08_priority", "Continuous    1357    1990    2242"),
    ("the oldest request has waited since the first second", "s09_starvation", "the oldest since 0.5 s"),
    ("all 20 tokens the client already shows differ", "s11_resume", "20 of the 20 tokens sent differ"),
    ("a new seed continues it differently", "s11_resume", "the next 20 equal the run never preempted: False"),
    ("only the saved generator gives the run that was never preempted", "s11_resume", "the next 20 equal it: True"),
    ("the 99th-percentile gap is 20.1\\,ms", "s13_chunked", "whole          20.1"),
    ("with 64 prompt tokens per step it is 7.6\\,ms", "s13_chunked", "   64           7.6                 84"),
    ("TTFT is better too", "s13_chunked", "whole          20.1                138"),
    ("the 90th-percentile TTFT reaches 3.7 seconds", "s13_chunked", "   16           3.8               3727"),
    ("refuses 448 of its 1219 requests", "s14_token_bucket", "4000    448   0"),
    ("TTFT falls from 136 to 15\\,ms", "s14_token_bucket", "none      0   0       52      136"),
    ("TTFT falls from 136 to 15\\,ms", "s14_token_bucket", "4000    448   0        4       15"),
    ("B, below every limit, is never refused", "s14_token_bucket", "2000    832   0"),
    ("median end-to-end time from 333 to 208\\,ms", "s15_sjf", "first come        333      989                825"),
    ("the longest wait from 0.8 to 6.6 seconds", "s15_sjf", "SJF oracle        208     2678               6599"),
    ("falls from 2.1 seconds to 0.9 at $\\sigma = 0.5$", "s15_sjf", "2064"),
    ("falls from 2.1 seconds to 0.9 at $\\sigma = 0.5$", "s15_sjf", "SJF s=0.5         217     3182               5313"),
    ("at $\\sigma = 1$ the 99th percentile is 3.5 seconds", "s15_sjf", "SJF s=1           222     3542"),
    ("42 and 38\\,ms under strict priority", "s16_table", "1  Strict             2196     3289               13       42"),
    ("42 and 38\\,ms under strict priority", "s16_table", "2  Strict              937     2842               13       38"),
    ("57 and 72 under VTC", "s16_table", "1  VTC                2189     3288               22       57"),
    ("57 and 72 under VTC", "s16_table", "2  VTC                 932     2842               24       72"),
    ("254 and 323 under round robin", "s16_table", "1  RoundRobin         2161     3279               53      254"),
    ("254 and 323 under round robin", "s16_table", "2  RoundRobin          908     2842               63      323"),
    ("A's share is the same 75\\,\\%", "s16_table", "1  VTC                2189     3288               22       57"
     "                  75%"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase.replace("\\\\", "\\") in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_claims_from_several_rows():
    sys.path.insert(0, str(HERE / "exercises"))
    from _policies import load

    ns = load()
    trace = ns["two_tenants"](60, 20)
    a = [r for r in trace if r.tenant == 0]
    assert len(a) == 1219 and {r.prompt for r in a} == {96} and round(96 / 16) == 6
    assert round(sum(r.prompt + r.output for r in a) / 20) == 6590 and "A asks for 6,590 tokens a second" in TEX
    assert round(sum(r.prompt for r in trace) / 20) == 6184 and "6,184 a second from both tenants" in TEX
    first = [r for r in ns["two_tenants"](20, 120, seconds=600.0) if r.t < 30]
    batch = [r for r in ns["simulate"](first, ns["Strict"](), ns["COST"], slots=8) if r.tenant == 0]
    assert len(batch) == 627 and sum(r.start < 30 for r in batch) == 12
    assert "Of the 627 batch requests that arrive in the first 30 seconds, 12 are admitted" in TEX
    assert round(2 * 524_288 / 32e9 * 1e6) == 33 and round(2 * 6.7e9 / 312e12 * 1e6) == 43
    assert round(3542 / 989, 1) == 3.6 and round(6599 / 825) == 8 and "3.6 times first come" in TEX
    assert round(2_000_000 / 400_000) == 5 and "five times as many input tokens as output tokens" in TEX


def test_measured_structure():
    """s01, s05, s10, s12: names, the trace's own counts, and orders of magnitude, never the digits of a time."""
    s01 = (OUT / "s01_two_tenants.txt").read_text(encoding="utf8").splitlines()[2:]
    assert [line.split()[:2] for line in s01] == [["B", "alone"], ["A", "and"], ["A", "and"]]
    assert [line.split()[-7:-4] for line in s01] == [["B", "417", "13,509"], ["A", "1219", "131,807"],
                                                     ["B", "417", "13,509"]]
    s05 = (OUT / "s05_vtc_engine.txt").read_text(encoding="utf8").splitlines()[2:]
    assert [line.split()[:3] for line in s05] == [[p, run, t] for p in ("Continuous", "VTC")
                                                  for run in ("engine", "simulator") for t in "AB"]
    s10 = (OUT / "s10_preempt_cost.txt").read_text(encoding="utf8").splitlines()[2:]
    assert [line.split()[:2] for line in s10] == [["16", "65,536"], ["64", "262,144"], ["112", "458,752"]]
    for line in s10:
        ms = [float(x) for x in re.findall(r"([\d.]+) ms", line)]
        assert ms[1] * 10 < ms[3]  # the copy two orders of magnitude under the prefill, measured
    s12 = (OUT / "s12_prefill_stall.txt").read_text(encoding="utf8").splitlines()
    alone = float(re.search(r"no prefill: ([\d.]+) ms", s12[1]).group(1))
    rows = [line.split() for line in s12[3:]]
    assert [(r[0], r[-1]) for r in rows] == [("112", "1"), ("64", "2"), ("32", "4"), ("16", "7")]
    assert all(float(r[1]) > 1.5 * alone for r in rows) and float(rows[0][1]) > 2.5 * alone


def test_figure_data():
    iso = [line.split(",") for line in (FIG / "isolation.csv").read_text().split()[1:]]
    assert [int(r[0]) for r in iso] == list(range(5, 101, 5))
    assert float(iso[-1][1]) > 5000 and max(float(r[2]) for r in iso) <= 40 and max(float(r[3]) for r in iso) <= 40
    share = [line.split(",") for line in (FIG / "share.csv").read_text().split()[1:]]
    assert all(0.48 < float(r[3]) < 0.52 for r in share[1:]) and all(0.69 < float(r[2]) < 0.73 for r in share)
    chunk = [line.split(",") for line in (FIG / "chunk.csv").read_text().split()[1:]]
    itl = [float(r[1]) for r in chunk]
    assert itl == sorted(itl) and float(chunk[0][2]) > 10_000 and float(chunk[8][2]) < 100
