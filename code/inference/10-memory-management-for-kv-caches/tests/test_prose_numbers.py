"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
The measured step (steps/MEASURED.txt) is checked for what does not depend on the machine only."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/10-memory-management-for-kv-caches.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/10-memory-management-for-kv-caches"

CLAIMS = [
    ("four fifths of that memory holds nothing", "s01_waste", "79% of the slot is empty"),
    ("a slot of 2048 positions 8\\,MiB", "s01_waste", "a slot of 2048 tokens: 8 MiB"),
    ("The median request ends at 368 tokens, and even the 99th percentile at 1534", "s01_waste", "p50 368, p90 801, p99 1534"),
    ("32 requests if each gets a slot and about 150", "s01_waste", "256 MiB holds 32 fixed slots, or 65,536 tokens: 150"),
    ("Request d gets blocks 2, 1, 0 and 8", "s02_blocks", "request d: 64 tokens -> blocks [2, 1, 0, 8]"),
    ("The logits are equal to the bit", "s03_table", "largest difference in the last logits: 0.0"),
    ("At 16 tokens a request wastes 7.5 rows on average", "s04_block_size", "   16           27.8         7.5"),
    ("1.7\\,\\% of the bytes it uses", "s04_block_size", "(1.7% of the bytes used)"),
    ("Paging puts 193 requests in flight on average where fixed slots put 58", "s05_capacity", "paged               193.1"),
    ("Paging puts 193 requests in flight on average where fixed slots put 58", "s05_capacity", "fixed                58.1"),
    ("Both requests share blocks 0 and 1, whose count is 2", "s07_prefix_share", "counts of the shared blocks: [2, 2]"),
    ("from 6 blocks instead of 8", "s07_prefix_share", "blocks in use: 6, against 8 without sharing"),
    ("five blocks instead of six", "s08_share_midblock", "blocks in use: 5, against 8"),
    ("one copy, and both requests", "s09_copy_on_write", "blocks copied before a write: 1"),
    ("the 161st request fails, as predicted", "s10_refcount_leak", "should run dry at request 161"),
    ("the 161st request fails, as predicted", "s10_refcount_leak", "after request 160: 0 blocks free"),
    ("At 4\\,096 blocks, 256\\,MiB at BASE's shape, the cache finds 60.9\\,\\%", "s11_evict", "4,096                   256      60.9%"),
    ("nearly all the 61.0\\,\\% that any cache could find", "s11_evict", "an unlimited cache would find 61.0%"),
    ("at 64 blocks it finds 17.0\\,\\%", "s11_evict", "64                     4      17.0%"),
    ("the table now lists block 0 twice", "s12_evict_live", "table [0, 1, 2, 0]: same 16 tokens as alone: False"),
    ("The second request is unharmed this time", "s12_evict_live", "table [3, 1]: same 16 tokens as alone: True"),
    ("runs 30 requests at a time", "s13_full", "the whole block, 2048         16,721        30.0"),
    ("which no server knows, runs 86", "s13_full", "5,849        85.7"),
    ("Reserving only the prompt runs 118 at a time", "s13_full", "4,248       118.3       1,603             305,690"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase.replace("\\\\", "\\") in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_claims_from_several_rows():
    assert 2 * 4 * 128 * 4 == 4096 and 2048 * 4096 == 8 * 2**20
    assert round(193.1 / 58.1) == 3 and round(162.7 / 125.2, 1) == 1.3
    assert round(305_690 / 885_050, 1) == 0.3  # a third of the 2000 requests' tokens
    assert 64 // 4 == 16 and 10 * 16 + 1 == 161
    assert round(1000 * 4096 / 1e6, 1) == 4.1  # the gather copies about 4 MB per step at 1000 tokens


def test_measured_structure():
    """s06: the step names and the order contiguous < every paged block size, never the digits of a time."""
    lines = (OUT / "s06_cost.txt").read_text(encoding="utf8").splitlines()[2:]
    times = [float(re.search(r"([\d.]+) ms", line).group(1)) for line in lines]
    assert [line.split(":")[0].strip() for line in lines] == ["contiguous cache"] + [
        f"paged, block {b:4}" for b in (1, 4, 16, 64, 256)]
    assert all(t > 1.2 * times[0] for t in times[1:])
    assert "about twice" in TEX


def test_figure_data():
    block = [line.split(",") for line in (FIG / "block_size.csv").read_text().split()[1:]]
    assert [int(r[0]) for r in block] == [2**i for i in range(12)]
    assert float(block[4][1]) == pytest.approx(1.7072) and float(block[-1][1]) == pytest.approx(368.1068)
    hit = [line.split(",") for line in (FIG / "hit_rate.csv").read_text().split()[1:]]
    assert [int(r[0]) for r in hit] == [2**i for i in range(4, 15)] and float(hit[-1][1]) == pytest.approx(61.03)
