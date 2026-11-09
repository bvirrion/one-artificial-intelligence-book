"""The solutions' numbers, recomputed by exercises/answers.py: from formulas where no model
is needed, and from the cached runs (`reference`) where one is. Memory is measured, so its
numbers are checked within a margin."""
import math
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "exercises"))
import answers  # noqa: E402
from harness import long, short  # noqa: E402
from lab.corpus import load_corpus  # noqa: E402
from lab.retrieval import load_vectors  # noqa: E402

RAW = (ROOT / "parts/language-models/solutions/28-project-a-long-document-model.tex"
       ).read_text("utf8")
SOL = " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", RAW).split())  # term links off


def has(*phrases):
    for p in phrases:
        assert p in SOL, p


def iv(lo, hi, digits=3):
    return f"$[{lo:.{digits}f}, {hi:.{digits}f}]$"


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


def test_intervals():
    for p, text in ((0.257, "0.257 gives "), (0.363, "0.363 gives "), (0.25, "0.25 gives ")):
        has(text + iv(*answers.interval(p)))
    lo, hi = answers.wilson(1.0)
    assert round(lo, 4) == 0.9874 and hi == pytest.approx(1.0)
    lo, hi = answers.wilson(0.36)
    has("$[0.9874, 1]$ at 1.000", f"$[{lo:.4f}, {hi:.4f}]$ at 0.36")
    lo, hi = answers.interval(0.36)
    has(f"against the normal $[{lo:.4f}, {hi:.4f}]$")


def test_retrieval_cost():
    rows = [answers.retrieval_cost(L) for L in (256, 512, 1024)]
    assert [r[0] for r in rows] == [6, 14, 30]
    assert [r[1] for r in rows] == [32_896, 131_328, 524_800]
    assert [r[2] for r in rows] == [16_384, 32_768, 65_536]
    assert rows[2][1] / rows[2][2] == pytest.approx(8, rel=0.01)
    has("6, 14 and 30", "32\\,896, 131\\,328 and 524\\,800", "16\\,384, 32\\,768 and 65\\,536",
        "eight times what the window does")


def test_skill_and_cost():
    s = answers.skill
    assert round(s(0.255), 4) == 0.0067 and round(s((0.3633 + 0.36) / 2), 4) == 0.1489
    assert round(s(0.72), 3) == 0.627 and round(s(0.72) / 45, 4) == 0.0139
    assert round(1 / (336 + 45), 4) == 0.0026 and round(s(0.72) / 45 * 381, 1) == 5.3
    assert round(s(0.3617) / (143.5 + 45), 4) == 0.0008
    lo, hi = answers.wilson(0.3617)
    assert (round(s(lo), 4), round(s(hi), 4)) == (0.0792, 0.2233)
    assert (round(s(lo) / 0.359, 3), round(s(hi) / 0.359, 3)) == (0.221, 0.622)
    lo, hi = answers.wilson(0.255)
    assert (round(s(lo), 4), round(s(hi), 4)) == (-0.0547, 0.0763)
    assert (round(s(lo) / 0.272, 3), round(s(hi) / 0.272, 3)) == (-0.201, 0.280)
    assert (round(s(lo) / 0.586, 3), round(s(hi) / 0.586, 3)) == (-0.093, 0.130)
    assert round(s(answers.wilson(1.0)[0]), 4) == 0.9831
    assert round(s(answers.wilson(1.0)[0]) / 0.85, 3) == 1.157
    for p, sk, lo_, hi_ in ((0.8, 0.733, 0.668, 0.788), (0.72, 0.627, 0.556, 0.690),
                            (0.607, 0.476, 0.401, 0.547), (250 / 300, 0.778, 0.716, 0.828)):
        lo, hi = answers.wilson(p)
        assert (round(s(p), 3), round(s(lo), 3), round(s(hi), 3)) == (sk, lo_, hi_)
    b = (0.727 - 0.457) / 2
    a = 0.727 + 8 * b
    assert (round(b, 3), round(a, 3), round(a - 9 * b, 3), round(a - 12 * b, 3)) == (
        0.135, 1.807, 0.592, 0.187)
    assert round(0.125 + 0.875 * 0.25, 3) == 0.344
    assert round(0.01 ** (1 / 400), 4) == 0.9886
    has("0.0139 per second of training", "0.0026 per second", "about 5.3 times",
        "$0.149/(143.5 + 45) = 0.0008$", "skill 1.000 in $[0.9831, 1]$",
        "0.0067 in $[-0.0547, 0.0763]$", "0.1489 in $[0.0792, 0.2233]$",
        "full $[1.157, 1.177]$, sparse $[0.221, 0.622]$, window $[-0.201, 0.280]$, state space "
        "$[-0.093, 0.130]$", "0.733 in $[0.668, 0.788]$, 0.627 in $[0.556, 0.690]$ and 0.476 in "
        "$[0.401, 0.547]$", "0.778 in $[0.716, 0.828]$", "$b = 0.135$ and $a = 1.807$",
        "the line gives 0.592", "at 4\\,096 it gives 0.187", "$0.125 + 0.875 \\times 0.25 = 0.344$",
        "$a = 0.01^{1/400} = 0.9886$")


@pytest.mark.reference
def test_records():
    pb = answers.per_second()
    assert [round(x, 3) for x in pb["full"][0]] == [1.0, 1.0] and round(pb["full"][1], 3) == 0.85
    assert round(pb["sparse"][1], 3) == 0.359 and round(pb["window"][1], 3) == 0.272
    assert round(pb["ssm"][1], 3) == 0.586
    assert round(answers.skill(1.0) / pb["full"][1], 3) == 1.177
    assert round(answers.skill(0.3617) / pb["sparse"][1], 3) == 0.415
    record = short()
    assert round(record["seconds"]) == 45 and round(record["seconds"] / 300, 3) == 0.148
    assert round(long("full", 1)["seconds"]) == 336
    seconds = [long(d, s)["seconds"] for d in ("sparse",) for s in (1, 2)]
    assert sum(seconds) / 2 == pytest.approx(143.5, abs=0.5)
    budget = long("full", 1, L=1024, steps=230, batch=8)
    assert set(budget["recall"].values()) == {1.0} and round(budget["seconds"]) == 378
    assert [r for _, r, _, _ in budget["curve"]] == [1.0] * 5
    full = [bool(h) for h in long("full", 1)["hits"]]
    sparse = [bool(h) for h in long("sparse", 1)["hits"]]
    w1, w2 = ([bool(h) for h in long("window", s)["hits"]] for s in (1, 2))
    assert sum(f and not s for f, s in zip(full, sparse, strict=True)) == 191
    assert sum(s and not f for f, s in zip(full, sparse, strict=True)) == 0
    assert sum(a != b for a, b in zip(w1, w2, strict=True)) == 153 and sum(w1) + sum(w2) == 153
    has("full 1.177, sparse 0.415, window 0.025, state space 0.011", "45 laptop seconds, 0.148 a step",
        "191 documents, the reverse on none", "disagree on 153 documents, 77 + 76",
        "in 378 laptop seconds")


@pytest.mark.reference
def test_cells(corpus):
    rows, expect = answers.cells(corpus, 256)
    assert all(on == 0 for _, on, _ in rows) and expect == pytest.approx(0.25)
    assert (rows[0][2], rows[-1][2]) == (247, 187)
    rows, expect = answers.cells(corpus, 512)
    assert [d for d, on, _ in rows if on == 1] == [0.1] and round(expect, 3) == 0.375
    assert [b for _, on, b in rows if on == 1] == [454]
    rows, expect = answers.cells(corpus, 1024)
    assert [d for d, on, _ in rows if on == 1] == [0.05] and [b for _, on, b in rows if on] == [965]
    has("187 to 247 back", "the depth 0.1 does, its code 454 back", "its code lies 965 back",
        "no code lies more than 503 back")


@pytest.mark.reference
def test_retrieval_variants(corpus):
    from harness import model

    reader, vectors = model("short"), load_vectors()
    assert [round(x, 3) for x in answers.exact_retrieval(corpus, reader)] == [1.0, 1.0]
    small = answers.small_chunks(corpus, reader, vectors)
    assert [round(x, 3) for x in small[32]] == [0.53, 0.663]
    assert [round(x, 3) for x in small[64]] == [0.587, 0.72]
    has("0.530 of the time at 512, and recall is 0.663", "0.587 and 0.720", "30 chunks instead of 14")


@pytest.mark.reference
def test_leak_and_anywhere(corpus):
    leak = answers.leak_distance(corpus)
    assert all(v["full"] == 1.0 for v in leak.values())
    assert [round(leak[b]["window"], 3) for b in (16, 64, 200, 400)] == [0.257, 0.28, 0.257, 0.257]
    far = answers.anywhere(corpus, load_vectors())
    got = {k: (n, round(a, 3), round(b, 3), round(c, 3)) for k, (n, a, b, c) in far.items()}
    assert got == {(0, 128): (141, 1.0, 0.83, 0.447), (128, 384): (314, 0.997, 0.691, 0.631),
                   (384, 512): (145, 0.993, 0.697, 0.621)}
    has("1.000 at 16, 64, 200 and 400", "0.257, 0.280, 0.257 and 0.257",
        "141 documents, full attention 1.000, retrieval 0.830, the chunk holding the needle 0.447",
        "314 documents, 0.997, 0.691 and 0.631", "145 documents, 0.993, 0.697 and 0.621")


@pytest.mark.reference
def test_decays():
    slowest, needed, left = answers.decays()
    assert [round(x, 4) for x in slowest] == [0.9904, 0.9913] and round(needed, 4) == 0.9886
    assert [f"{x:.2e}" for x in left] == ["2.10e-02", "3.07e-02"]
    has("0.9904 and 0.9913 in the two blocks", "$2.10 \\times 10^{-2}$ and $3.07 \\times 10^{-2}$")


@pytest.mark.reference
def test_memory_batches(corpus):
    _, _, _, memory = answers.problem(corpus)
    mb = {b: int(re.search(r"(\d+) MB", line)[1]) for b, line in memory.items()}
    assert 600 < mb[8] < 700 and 300 < mb[4] < 360
    assert math.isclose(mb[8] / 8 / (399 / 16), 3.3, abs_tol=0.15)
    has("about 650~MB, and one of 4 about 330~MB", "about 81~MB at 1\\,024 against 25~MB at 512, 3.3 times")
