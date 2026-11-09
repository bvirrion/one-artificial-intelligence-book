"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
The trace, the port check and the fleet are exact; every run of the engines is measured, so those claims are
reference tests, true of the capture the book prints."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/26-project-compare-two-serving-designs.tex").read_text(encoding="utf8")
               .split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/26-project-compare-two-serving-designs"

EXACT = [
    ("134 requests, 3.4 a second", "s02_trace", "134 requests, 27 from agents, 3.43 a second"),
    ("prompts of 710 tokens at the median and 1\\,922 at the 99th", "s02_trace", "710/1553/1922"),
    ("would already hold 63\\,\\% of the blocks", "s02_trace", "one endless cache for both would hold 63%"),
    ("so the share falls to 47\\,\\%", "s02_trace", "an endless cache each would hold 47%"),
    ("B's two engines receive 72\\,611 and 65\\,969 tokens, A's 68\\,315 and 70\\,265", "s02_trace",
     "tokens per engine 72,611 and 65,969"),
    ("exited with code~1, the router could not bind 30261 and panicked with code~101", "s05_same_ports",
     "codes [1, 101]"),
    ("a tail of the first token of 982\\,ms against A's 152", "s11_sim_scale", "p99  982 ms"),
    ("slightly lower goodput, 7.92 against 8.10", "s11_sim_scale", "goodput   7.92/s"),
    ("A keeps 30\\,\\% of prompt tokens cached and B 61\\,\\%", "s11_sim_scale", "63.68/s, TTFT p50  55 ms p99  161 ms, prompt tokens cached  30%"),
    ("its first token's tail stays at 161\\,ms", "s11_sim_scale", "p99  161 ms"),
    ("B gets 72.3 requests a second within the targets against A's 63.7", "s11_sim_scale", "goodput  72.29/s"),
    ("0.95 dollars a million good tokens for A against 0.84 for B and 0.83 bounded", "s12_cost",
     "B, bounded: $0.83 a million good tokens"),
    ("A's 12\\,\\% of tokens that miss their targets", "s12_cost", "88% of the tokens are good"),
]
MEASURED = [
    ("Design A serves 3.35 requests a second within the targets, all 134 offered in 40 seconds, and refuses none",
     "s03_design_a", "goodput 3.35/s, refused  0"),
    ("342\\,ms at the 99th percentile", "s03_design_a", "p99  342 ms"),
    ("The gap between tokens is 0.33\\,ms at the median", "s03_design_a", "ITL p50 0.33 ms"),
    ("computed for 20.6 seconds between them", "s03_design_a", "compute 20.6 s"),
    ("about a third of a second to prefill", "s10_sim_validate", "prefill 172.8 us a token"),
    ("287\\,ms against 333", "s04_design_b", "TTFT p50  53 p99  333 ms"),
    ("tail of the first token is 14\\,\\% shorter", "s04_design_b", "TTFT p99 -14%, compute -17%"),
    ("17\\,\\% less, 16.6 seconds against 20.0", "s04_design_b", "hits 4317, compute 16.6 s"),
    ("its compute from 20.6 to 20.0 seconds", "s04_design_b", "hits 3254, compute 20.0 s"),
    ("4\\,753 blocks hit for B after A", "s06_order_effect", "hits 4753"),
    ("4\\,300 for A after B", "s06_order_effect", "hits 4300"),
    ("The second run's median first token is 31 or 15\\,ms, the first's 51 or 46\\,ms", "s06_order_effect",
     "A, second goodput 3.33/s, refused  0, TTFT p50  15"),
    ("B wins on the median first token by 39\\,\\%", "s06_order_effect", "TTFT p50 -39%"),
    ("A has the faster median first token by a factor of three", "s06_order_effect", "TTFT p50 +203%"),
    ("hit the caches 3\\,254 times", "s07_a_vs_a", "pair 3b   goodput 3.35/s, refused  0"),
    ("the median first token by up to 5.6\\,\\%, its tail by 4.7\\,\\%", "s07_a_vs_a", "floor 4.7%"),
    ("the median gap between tokens by 3.4\\,\\% and the workers' compute by 5.0\\,\\%", "s07_a_vs_a", "floor 5.0%"),
    ("the first pair's workers computed 19.5 and 18.6 seconds", "s07_a_vs_a", "hits 3254, compute 18.6 s"),
    ("the four runs after them 16.5 to 16.7", "s07_a_vs_a", "pair 2a   goodput 3.35/s, refused  0, TTFT p50  46 p99  272 ms, ITL p50 0.26 ms, hits 3254, compute 16.6 s"),
    ("A floor of 0.0\\,\\% for goodput", "s07_a_vs_a", "floor 0.0%"),
    ("an interval of 16 to 21\\,\\% beyond a floor of 5.6\\,\\%", "s08_paired", "-18.1% [-20.6%, -15.8%]  floor  5.6%  B lower"),
    ("18 to 25\\,\\% beyond a floor of 4.7\\,\\%", "s08_paired", "-21.1% [-24.6%, -17.7%]  floor  4.7%  B lower"),
    ("15 to 18\\,\\% beyond a floor of 5.0\\,\\%", "s08_paired", "-16.3% [-18.2%, -15.1%]  floor  5.0%  B lower"),
    ("$+1.0\\,\\%$, inside its floor", "s08_paired", "+1.0% [ -0.5%,  +2.4%]  floor  3.4%  B no difference shown"),
    ("On the laptop, B computed 16\\,\\% less than A", "s08_paired", "compute  -16.3%"),
    ("A refuses 3 requests and B none, and B's goodput is 0.05 a second higher, 5.65 against 5.60", "s09_load_sweep",
     "goodput A 5.60, B 5.65; B - A +0.05 [+0.05, +0.05]; refused A 3, B 0"),
    ("At 2.1 and 4.2 requests a second it is 385 and 806 for both designs", "s09_load_sweep", "tokens/s A 806, B 806"),
    ("At 5.7 it is 1\\,161 and 1\\,165", "s09_load_sweep", "tokens/s A 1161, B 1165"),
    ("The tails of the first token are within 4 and 21\\,\\%", "s10_sim_validate", "-4%     +26%"),
    ("off by 35 and 23\\,\\% for the first token and by 26 and 45\\,\\% for the gaps", "s10_sim_validate",
     "+23%     -21%     +45%   within 25%: goodput, ttft50, ttft99"),
    ("a fixed cost of $-0.18$\\,ms", "s10_sim_validate", "a step -0.180 ms"),
    ("the workers' compute rises by 15.7\\,\\%, with an interval of 12.0 to 18.2\\,\\%", "s13_mutant",
     "+15.7% [+12.0%, +18.2%]"),
    ("the median first token by 18\\,\\%, its tail by 25\\,\\% and the median gap by 19\\,\\%", "s13_mutant",
     "itl50    +18.7% [+15.3%, +21.3%]"),
    ("3.3\\,\\% more compute, with an interval of 2.0 to 4.5\\,\\%", "s13_mutant",
     "+3.3% [ +2.0%,  +4.5%]  floor  5.0%  B' no difference shown"),
    ("the median gap, 4.6\\,\\% longer against a floor of 3.4\\,\\%", "s13_mutant", "+4.6% [ +2.2%,  +7.0%]  floor  3.4%  B' higher"),
    ("0.0006 dollars a million tokens against 0.0007", "s12_cost", "$0.0006 with the cores always busy"),
    ("The rule chooses A", "s14_report", "DECISION  design A"),
]


@pytest.mark.parametrize("phrase,step,printed", EXACT)
def test_exact_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


@pytest.mark.reference
@pytest.mark.parametrize("phrase,step,printed", MEASURED)
def test_measured_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round(134 / 40, 2) == 3.35 and "3.35 requests a second within the targets, all 134 offered in 40 seconds" in TEX
    assert round(1900 * 172.8e-6, 2) == 0.33 and "about a third of a second to prefill" in TEX
    assert round(20 / 0.33, -1) == 60 and "sixty times inside its target" in TEX
    assert round(20.6 / 80 * 100) == 26 and "about 26\\,\\% of their 80 seconds" in TEX
    assert round(46 / 15) == 3 and "by a factor of three" in TEX
    assert round((1165 / 1161 - 1) * 100, 1) == 0.3 and round((5.65 / 5.60 - 1) * 100, 1) == 0.9
    assert "0.3\\,\\% apart, while B's goodput is 0.9\\,\\% ahead" in TEX
    assert round(1 - 0.840 / 0.949, 2) == 0.11 and "11\\,\\% less" in TEX  # the figure data's digits


def test_figure_data():
    rows = list(csv.DictReader((FIG / "cost.csv").open()))
    assert [r["load"] for r in rows] == ["2.2", "4.6", "9.0"]
    assert float(rows[1]["a"]) == pytest.approx(0.949, abs=1e-3) and float(rows[1]["b"]) == pytest.approx(0.840, abs=1e-3)
    assert float(rows[2]["b"]) < float(rows[2]["a"]) / 1.9  # "half of A's cost"
    assert rows[0]["a"] == rows[0]["b"] == rows[0]["bounded"]


def test_second_idle_capture():
    """The report's paragraph on the second idle capture, from its saved runs in sources/."""
    import json
    import os
    import runpy

    src = ROOT / "sources/inference/26-idle-rerun-2"
    cwd = os.getcwd()
    os.chdir(HERE)
    try:
        P = runpy.run_path("steps/s08_paired.py")  # its verdict and floors, without running a pair
    finally:
        os.chdir(cwd)
    noise, pairs, mutant = (json.loads((src / f"{s}.json").read_text()) for s in ("s07_a_vs_a", "s08_paired", "s13_mutant"))
    floors = {m: max(abs(d[m]) for d in map(P["N"]["relative"], noise)) for m in P["N"]["METRICS"]}

    def says(runs, a, b, m):
        mean, _, _, verdict = P["verdict"]([p[b][m] / p[a][m] - 1 for p in runs], floors[m])
        return round(mean * 100, 1), verdict

    assert says(pairs, "A", "B", "goodput") == (0.0, "no difference shown")
    assert [round(-says(pairs, "A", "B", m)[0]) for m in ("ttft50", "ttft99", "compute")] == [10, 13, 14]
    assert says(pairs, "A", "B", "itl50") == (8.2, "higher")
    assert says(mutant["1.03"], "B", "B'", "compute") == (3.9, "higher") and round(floors["compute"] * 100, 1) == 3.1
    assert "DECISION  design A" in (src / "s14_report.txt").read_text()
    for phrase in ("a first token 10 to 13\\,\\% sooner and 14\\,\\% less compute",
                   "was 8.2\\,\\% longer and called higher",
                   "was 3.9\\,\\% more under a floor of 3.1\\,\\%, and was called"):
        assert phrase in TEX, phrase
