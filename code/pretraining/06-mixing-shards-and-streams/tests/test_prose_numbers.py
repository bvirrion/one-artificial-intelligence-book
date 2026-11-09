"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/06-mixing-shards-and-streams.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("3\\,846\\,230 tokens in 1\\,500 documents take 29.3\\,MiB as 64-bit integers", "s01_array", "1500 documents, 3,846,230 tokens"),
    ("3\\,846\\,230 tokens in 1\\,500 documents take 29.3\\,MiB as 64-bit integers", "s01_array", "in memory as int64: 29.3 MiB"),
    ("Fifteen trillion tokens would take about 112\\,000\\,GiB, or 27\\,940\\,GiB as 16-bit integers", "s01_array", "15,000,000,000,000 tokens:    111,759 GiB as int64,    27,940 GiB as uint16"),
    ("needs 1\\,863\\,GiB even at two bytes a token", "s01_array", " 1,000,000,000,000 tokens:      7,451 GiB as int64,     1,863 GiB as uint16"),
    ("122 shards, from 5 for code to 46 for quant", "s02_write", "122 shards, shards per domain: {'math': 12, 'physics': 12, 'biology': 16, 'chemistry': 12, 'earth': 19, 'quant': 46, 'code': 5}"),
    ("The files hold exactly two bytes per token", "s02_write", "3,846,230 tokens, 7,692,460 bytes"),
    ("The tokenizer has 528 ids", "s02_write", "vocabulary 528: ids need 2 bytes"),
    ("Random windows touch a new block each time, 20\\,000 in all; windows in order touch 40", "s03_read", "   random: 20,000 windows in"),
    ("Random windows touch a new block each time, 20\\,000 in all; windows in order touch 40", "s03_read", "reads of 1 MiB needed: 20,000"),
    ("Random windows touch a new block each time, 20\\,000 in all; windows in order touch 40", "s03_read", "reads of 1 MiB needed: 40"),
    ("chemistry from 3.656 to 3.229 between steps 1\\,200 and 1\\,400", "s04_order", " 1200     3.678     3.716     3.566     3.691     3.656"),
    ("chemistry from 3.656 to 3.229 between steps 1\\,200 and 1\\,400", "s04_order", " 1400     3.476     3.594     3.377     3.603     3.229"),
    ("Code, never reached, ends at 5.478", "s04_order", " 2000     3.414     3.540     3.332     3.599     3.210     3.324     3.621     5.478"),
    ("The training loss falls to 2.229, below that of the correct run, while every held-out loss rises above 10", "s05_bytes", "  600     2.229    10.584    11.016    11.530    11.277    11.673    11.414    10.342"),
    ("With a buffer of 1\\,024 windows, 87.6\\,\\% of windows follow one of their own domain", "s06_buffer", "   1024        0.876"),
    ("Even at 16\\,384 the share is 0.353, and code first appears at window 40\\,454", "s06_buffer", "  16384        0.353             40,454"),
    ("If windows were drawn independently, that would happen with probability $\\sum_d p_d^2 = 0.220$", "s06_buffer", "P(same domain as the previous) = 0.220"),
    ("one epoch, 59\\,979 windows", "s06_buffer", "59,979 windows in an epoch"),
    ("a buffer of 1\\,024 brings the share down to 0.386, and 16\\,384 to 0.227", "s07_shuffled", "   1024        0.386"),
    ("a buffer of 1\\,024 brings the share down to 0.386, and 16\\,384 to 0.227", "s07_shuffled", "  16384        0.227"),
    ("Read the corpus as it is and code is 3.5\\,\\% of it", "s08_mix", "code: 134,291 tokens, 3.5% of the corpus"),
    ("Code is read at 0.094 to 0.102 for five blocks, 0.034 in the sixth, and never after", "s08_mix", "20,000-23,999     0.093     0.101     0.126     0.100     0.165     0.381     0.034"),
    ("Code is read at 0.094 to 0.102 for five blocks, 0.034 in the sixth, and never after", "s08_mix", "28,000-31,999     0.101     0.108     0.134     0.096     0.163     0.397     0.000"),
    ("Code is read at 0.094 to 0.103 until step 1\\,200, at 0.067 in the next 200 steps, then not at all", "s09_ran_out", " 1400     0.067"),
    ("Its held-out loss stops at 3.529 and ends at 3.568", "s09_ran_out", "3.157     3.568"),
    ("Its held-out loss stops at 3.529 and ends at 3.568", "s09_ran_out", "3.269     3.529"),
    ("At the end of the run it is 3.568, against 3.305", "s10_cycle", "3.160     3.305"),
    ("Its held-out loss falls to 3.305, 0.26 below the run in which it ran out", "s10_cycle", " 2000     0.091     3.488     3.402     3.379     3.763     3.426     3.392     3.160     3.305"),
    ("After 10 seconds the watchdog interrupts the generator of the empty domain, with 16 windows read", "s11_empty", "TimeoutError: no batch after 10 s; 16 windows read; it was raised inside domain_windows()"),
    ("Code's loss falls from 5.253 at weight 0 to 2.876 at 0.4; the books' mean rises from 3.349 to 3.553", "s12_law", "code weight 0.00: code 5.253, the six book domains 3.349"),
    ("Code's loss falls from 5.253 at weight 0 to 2.876 at 0.4; the books' mean rises from 3.349 to 3.553", "s12_law", "code weight 0.40: code 2.876, the six book domains 3.553"),
    ("Fitted without the point at 0, the law predicts code at 0.3 within 0.002, and books within 0.002", "s12_law", "without 0.0, code: L(w) = 2.818 + 0.996 exp(-7.04 w); L(0.3) = 2.938, measured 2.940"),
    ("Fitted without the point at 0, the law predicts code at 0.3 within 0.002, and books within 0.002", "s12_law", "without 0.0, books: L(w) = 5.477 - 2.121 exp(-0.24 w); L(0.3) = 3.504, measured 3.506"),
    ("misses the measured point at 0.3 by 0.06", "s12_law", "five points, code: L(w) = 3.002 + 2.240 exp(-26.37 w); L(0.3) = 3.003, measured 2.940"),
    ("and says 3.8 at weight 0, where the measured loss is 5.253", "s12_law", "L(0) = 3.814, measured 5.253"),
    ("The online mixture lowers the mean over the seven domains from 3.404 and 3.376 to 3.344 and 3.338", "s13_online", "fixed       0     3.402     3.379     3.763     3.426     3.392     3.160     3.305   3.404  0.100"),
    ("The online mixture lowers the mean over the seven domains from 3.404 and 3.376 to 3.344 and 3.338", "s13_online", "fixed       1     3.332     3.353     3.760     3.372     3.431     3.101     3.286   3.376  0.100"),
    ("It ends with code at 0.14, and quant is worse with both seeds", "s13_online", "online      0     3.272     3.299     3.683     3.310     3.368     3.256     3.219   3.344  0.138"),
    ("It ends with code at 0.14, and quant is worse with both seeds", "s13_online", "online      1     3.277     3.274     3.701     3.296     3.366     3.269     3.184   3.338  0.140"),
    ("The state is 25\\,804 bytes of JSON, and the 100 batches after a restore are identical", "s14_state", "the state is 25,804 bytes of JSON"),
    ("The state is 25\\,804 bytes of JSON, and the 100 batches after a restore are identical", "s14_state", "the next 100 batches after a restore are identical: True"),
    ("A weight on a missing domain is refused at once", "s14_state", "ValueError: domain 'news' has weight 0.05 and no shards"),
    ("Four ranks get 2, 1, 1 and 1 code shards", "s14_state", "shards of code per rank, of 4: [2, 1, 1, 1]"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_derived_numbers():
    assert round(15e12 * 8 / 2**30, -3) == 112_000 and "about 112\\,000\\,GiB" in TEX
    assert 4 * 511 + 50 == 2094 and round(2094 / 1.6) == 1309 and "$2\\,094 / 1.6 \\approx 1\\,309$" in TEX
    assert round(3.568 - 3.305, 2) == 0.26
    assert max(abs(a - b) for a, b in zip((3.380, 3.359, 3.738, 3.400, 3.374, 3.157),
                                           (3.402, 3.379, 3.763, 3.426, 3.392, 3.160), strict=True)) < 0.03
    assert "end within 0.03 of that run" in TEX
    assert round(0.227 - 0.220, 3) == 0.007 and "within 0.007 of independent draws" in TEX
    assert 0x20F == 527 and 527 >> 8 == 2 and "which is 0, 1 or 2" in TEX
    assert round(__import__("math").log(528), 2) == 6.27
    assert 64 * 2 + 2 == 130 and "a request per 130 bytes" in TEX
    assert round(3.521 - 3.305, 3) == 0.216 and round(3.420 - 3.374, 3) == 0.046
    assert round(3.066 - 2.876, 3) == 0.190 and round(3.553 - 3.449, 3) == 0.104
    assert "lowers code's loss by 0.216 and raises the books' by 0.046" in TEX and "code gains 0.190 and the books lose 0.104" in TEX
    assert round(3.003 - 2.940, 2) == 0.06
    assert round(3.404 - 3.344, 3) == 0.060 and round(3.376 - 3.338, 3) == 0.038 and round(3.404 - 3.376, 3) == 0.028
    assert "by 0.060 and 0.038, more than the 0.028" in TEX
    n = dict(math=360793, physics=389827, biology=495822, chemistry=382317, earth=595502, quant=1487678)
    w = [0.9 * v / sum(n.values()) for v in n.values()] + [0.1]
    rows = [[3.402, 3.379, 3.763, 3.426, 3.392, 3.160, 3.305], [3.272, 3.299, 3.683, 3.310, 3.368, 3.256, 3.219],
            [3.332, 3.353, 3.760, 3.372, 3.431, 3.101, 3.286], [3.277, 3.274, 3.701, 3.296, 3.366, 3.269, 3.184]]
    f0, o0, f1, o1 = (sum(a * b for a, b in zip(w, r, strict=True)) for r in rows)
    assert round(f0 - o0, 3) == 0.017 and round(o1 - f1, 3) == 0.015 and round(w[5], 2) == 0.36
    assert "wins by 0.017 with one seed and loses by 0.015 with the other" in TEX and "counts quant for 36\\,\\%" in TEX
    assert round(3.256 - 3.160, 2) == 0.10 and round(3.269 - 3.101, 2) == 0.17 and "loses 0.10 and 0.17" in TEX
