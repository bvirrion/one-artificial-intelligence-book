"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Measured steps (steps/MEASURED.txt) are checked for what does not depend on the machine only."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/09-continuous-batching.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/09-continuous-batching"

CLAIMS = [
    ("then 9 more for the ninth request alone, 108 in all", "s03_static", "decode steps 108"),
    ("Of the 864 slot-steps those steps offered, 216 wrote a token", "s03_static",
     "slot-steps 864, of which used 216 (25%)"),
    ("seven slots idle for 70 to 91 of the batch's 99 decode steps", "s03_static",
     "request 4:  30 tokens; its slot then idles for 70 steps"),
    ("seven slots idle for 70 to 91 of the batch's 99 decode steps", "s03_static",
     "request 2:   9 tokens; its slot then idles for 91 steps"),
    ("The ninth request waited for 100 tokens of another request", "s03_static",
     "request 8 starts after 100 of request 7's tokens"),
    ("two of 24 tokens right for the two-token prompt, and none for two of the others", "s04_padding",
     "prompt of  2 tokens:  2/24 tokens as alone"),
    ("two of 24 tokens right for the two-token prompt, and none for two of the others", "s04_padding",
     "prompt of  8 tokens:  0/24 tokens as alone"),
    ("only the longest prompt, which has no padding, matches", "s04_padding",
     "prompt of 22 tokens: 24/24 tokens as alone"),
    ("and passes: 24 of 24 for every prompt", "s04_padding", "PyEngine, a position per slot: [24, 24, 24, 24]"),
    ("about 400 requests waiting at once", "s10_why_gain", "391 requests"),
    ("The gain cannot pass $1 / (1 - 0.34)$", "s10_why_gain", "static batches leave 34% of their slot-steps idle"),
    ("continuous batching gains nothing at the ceiling", "s10_why_gain", "    0.0         15656             15656   1.00"),
    ("a model of 6.7 billion parameters in 16-bit on one A100 gives a ratio over 150", "s13_public_constants",
     "t_a/t_b = 153"),
    ("continuous batching doubles the ceiling", "s13_public_constants", "    8            468                976   2.08"),
    ("continuous batching doubles the ceiling", "s13_public_constants", "   32           1049               2371   2.26"),
    ("The leaky engine finishes its first four requests", "s15_slot_leak", "4 finished, then every slot was held"),
    ("the scheduler sees no running sequence", "s15_slot_leak", "waiting and 0 running after 5.0 s"),
    ("more than half of their 16-token blocks", "s14_trace", "prefix blocks an infinite cache would already hold: 57%"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_claims_from_several_rows():
    assert 99 + 9 == 108 and 8 * 108 == 864 and sum(n - 1 for n in (12, 20, 9, 15, 30, 11, 18, 100)) + 9 == 216
    assert round(1 / (1 - 0.34), 1) == 1.5 and round(30 * 0.2) == 6
    assert "about seventy times" in TEX and "a ratio over 150" in TEX


def rows(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8").splitlines()[1:]


def test_measured_structure():
    """The measured steps: counts, shapes and orderings, never the digits of a time."""
    for step in ("s01_batch_cost", "s02_batch_cost_cpp"):
        lines = rows(step)
        assert [int(re.search(r"B = +(\d+)", line).group(1)) for line in lines[:-1]] == [1, 2, 4, 8, 16, 32, 64]
    torch_ms = [float(line.split()[3]) for line in rows("s01_batch_cost")[:-1]]
    cpp_ms = [float(line.split()[3]) for line in rows("s02_batch_cost_cpp")[:-1]]
    assert torch_ms[-1] < 6 * torch_ms[0] and cpp_ms[-1] > 30 * cpp_ms[0]
    closed = re.search(r"p99 +([\d.]+) ms, max +([\d.]+)", rows("s05_closed_loop")[0])
    opened = re.search(r"p99 +([\d.]+) ms, max +([\d.]+)", rows("s06_open_loop")[1])
    assert float(closed.group(1)) < 500 < 1500 < float(opened.group(1)) and float(closed.group(2)) > 1900
    for step in ("s07_static_load", "s08_continuous"):
        assert [line.split()[0] for line in rows(step)[1:]] == ["15", "30", "45"]
    little = [re.findall(r"[\d.]+", line) for line in rows("s12_littles_law")]
    assert all(abs(float(r[0]) - float(r[-1])) < 0.01 * float(r[-1]) + 0.01 for r in little)
    trace = rows("s14_trace")[0]
    assert "38 requests in 20 sessions" in trace and "prompt p50/p90 559/1151" in trace


def test_figure_data():
    steps = [line.split(",") for line in (FIG / "measured_steps.csv").read_text().split()[1:]]
    assert [r[0] for r in steps] == ["1", "2", "4", "8", "16", "32", "64"]
    goodput = [line.split(",") for line in (FIG / "measured_goodput.csv").read_text().split()[1:]]
    assert [float(r[0]) for r in goodput] == [10, 20, 30, 40, 50, 60]
    loops = [list(map(float, line.split(","))) for line in (FIG / "measured_loops.csv").read_text().split()[1:]]
    assert len(loops) == 4 and all(o > c for _, c, o in loops[1:])
