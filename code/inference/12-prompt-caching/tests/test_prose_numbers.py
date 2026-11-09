"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
The measured steps (steps/MEASURED.txt) are checked for what does not depend on the machine only."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/12-prompt-caching.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/12-prompt-caching"

CLAIMS = [
    ("prefills 12 tokens instead of 104", "s01_hit_by_hand", "prompt 104 tokens, of which 92 are the saved prefix"),
    ("writes the same next token", "s01_hit_by_hand", "same next token: True"),
    ("another question finds 80 tokens", "s02_blocks", "' what is a cell?'         98 tokens,  80 from the cache"),
    ("finds all six full blocks, 96 tokens", "s02_blocks", "104 tokens,  96 from the cache"),
    ("Every reply equals the prompt computed alone", "s02_blocks", "reply as computed alone: True"),
    ("in layer 0 they are exact", "s03_unchained", "layer 0: largest difference in the passage's keys 0.000"),
    ("in layers 1 to 3 they differ by up to 1.07", "s03_unchained", "layer 3: largest difference in the passage's keys 1.066"),
    ("differs from the prompt computed alone", "s03_unchained", "second   32 tokens from the cache; same reply as alone: False"),
    ("The second request now finds nothing and is right", "s04_chained",
     "second    0 tokens from the cache; same reply as alone: True"),
    ("changes the key of its own block and of every block after it", "s04_chained",
     "token 40 changed: keys of blocks [2, 3] change"),
    ("99.7 to 100\\,\\% of its requests hitting", "s05_trace_hits", "agent, 120 sessions              318                     99.7%"),
    ("a third of the prompt tokens are found", "s05_trace_hits", "chat, 1 turn, 1 system          3706                    100.0%             33.9%"),
    ("moves it from 55.5 to 63.4\\,\\%", "s05_trace_hits", "chat, 1 turn, 3 systems         3607                     99.9%             55.5%"),
    ("moves it from 55.5 to 63.4\\,\\%", "s05_trace_hits", "chat, 6 turns, 3 systems        1861                     99.8%             63.4%"),
    ("two requests a second apart share no block", "s06_date_string", "time on the first line: 0 of 6 blocks shared"),
    ("they share five of six", "s06_date_string", "time on the last line:  5 of 6 blocks shared"),
    ("from 60.4 to 7.4\\,\\%", "s06_date_string", "as generated          60.4% of prompt tokens found"),
    ("from 60.4 to 7.4\\,\\%", "s06_date_string", "dated to the second    7.4% of prompt tokens found"),
    ("halves the blocks shared", "s07_template", "the tools in another order                      6/12      12/12"),
    ("halves the blocks shared", "s07_template", "a client that writes compact JSON               5/12      12/12"),
    ("30 seconds find 53.7\\,\\% of the tokens", "s08_ttl", "chat         30         53.7%"),
    ("five minutes find all 60.4\\,\\%", "s08_ttl", "chat        300         60.4%        8,522            0.52              67"),
    ("5 seconds already find 53.9\\,\\%", "s08_ttl", "agent         5         53.9%"),
    ("An hour, which in a trace of 30 minutes keeps everything, holds 207\\,GiB", "s08_ttl",
     "chat       3600         60.4%       26,503            1.62             207"),
    ("on both traces the input bill falls to 55\\,\\%", "s09_economics", " 1.25  0.10      300               0.28       55.3%        54.4%"),
    ("52\\,\\% when reads cost 0.05", "s09_economics", " 1.25  0.05      300               0.26       52.2%        51.3%"),
    ("saves only 16\\,\\%", "s09_economics", " 2.00  0.10     3600               1.11       84.2%        82.9%"),
    ("at 2.5 it costs more than no cache", "s09_economics", " 2.50  0.10     3600               1.67      103.5%       101.9%"),
    ("raises and says which model wrote the state", "s12_stale", "ValueError: KV written by model"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase.replace("\\\\", "\\") in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round(92 / 16) == 6 and 92 - 5 * 16 == 12 and "five full blocks and 12 tokens more" in TEX
    assert round(8522 * 16 * 524_288 / 2**30) == 67 and 67 * 2**30 / 1e9 < 80
    assert (2.0 - 1) / (1 - 0.1) < 2 and (1.9 - 1) / (1 - 0.1) == pytest.approx(1.0)
    assert round(100 - 84.2) == 16 and "any premium up to 1.9 pays back with one reuse" in TEX
    assert round(2 * 6.7e9 / 312e12 * 1e6) == 43 and round(524_288 / 43e-6 / 1e9) == 12
    assert 92 * 4096 // 1024 == 368 and 64 * 16 * 4096 == 4 * 2**20


def test_measured_structure():
    """s01, s10, s11, s13: counts, verdicts and orders of magnitude, never the digits of a time."""
    s01 = (OUT / "s01_hit_by_hand.txt").read_text(encoding="utf8")
    cold, warm = (float(x) for x in re.search(r"TTFT cold ([\d.]+) ms, warm ([\d.]+) ms", s01).groups())
    assert warm < cold / 2 and "under half the time" in TEX
    s10 = (OUT / "s10_isolation.txt").read_text(encoding="utf8").splitlines()[1:]
    right = [int(re.search(r"right guesses: (\d+) of 20", line).group(1)) for line in s10]
    assert right[0] == 20 and right[1] <= 10 and "right 20 times in 20" in TEX
    s11 = (OUT / "s11_tier.txt").read_text(encoding="utf8").splitlines()[1:]
    assert s11[0] == "prefix of 92 tokens: 368 KiB of keys and values"
    t = {line[:25].strip(): float(line[25:].split()[0]) for line in s11[1:]}
    assert t["copy from memory"] < 0.1 < t["read file, pages dropped"] < t["recompute (prefill)"] / 3
    s13 = [line for line in (OUT / "s13_report.txt").read_text(encoding="utf8").splitlines()[3:]]
    rows = {line[:29].strip(): line[29:].split() for line in s13}
    assert list(rows) == ["none, one forward", "every block, one at a time", "leading run, 16 blocks",
                          "leading run, 64 blocks", "leading run, 256 blocks", "leading run, unlimited"]
    assert [r[0] for r in rows.values()] == ["0.0%", "54.1%", "38.6%", "51.4%", "52.2%", "52.2%"]
    none, block, best = (float(rows[k][1]) for k in ("none, one forward", "every block, one at a time",
                                                     "leading run, 64 blocks"))
    assert block > none > best and "slower than no cache at all" in TEX
    assert "451 requests" in (OUT / "s13_report.txt").read_text(encoding="utf8")


def test_figure_data():
    ttl = [[float(x) for x in line.split(",")] for line in (FIG / "ttl.csv").read_text().split()[1:]]
    assert [r[1] for r in ttl] == sorted(r[1] for r in ttl) and ttl[-1][1] == 60.42 and ttl[-1][2] == 61.21
    even = [[float(x) for x in line.split(",")] for line in (FIG / "breakeven.csv").read_text().split()[1:]]
    assert even[0][1:] == [0, 0, 0] and even[-1][0] == 3.0 and even[-1][2] == pytest.approx(2 / 0.9, abs=1e-4)
    ttft = [[float(x) for x in line.split(",")] for line in (FIG / "measured_ttft.csv").read_text().split()[1:]]
    assert [r[0] for r in ttft] == [16, 32, 48, 64, 80, 96, 112]
    assert all(r[2] < r[1] for r in ttft) and ttft[-1][1] > 2 * ttft[-1][2]
