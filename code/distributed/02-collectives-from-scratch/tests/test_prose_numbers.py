"""Each claim the prose makes about a run: the phrase is in the text, and the output agrees. Timings are checked as ranges or
orderings only, since the measured steps are recaptured on a quiet machine."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/distributed/02-collectives-from-scratch.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # without the generated links
OUT = HERE / "outputs"


def out(stem):
    return (OUT / f"{stem}.txt").read_text(encoding="utf8")


def table(stem, header):
    """{first column: [the other columns]} of the printed table after `header`, commas removed."""
    lines = out(stem).splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header)) + 1
    rows = {}
    for line in lines[start:]:
        parts = line.replace(",", "").split()
        if not parts or not parts[0].isdigit():
            break
        rows[int(parts[0])] = [float(x) for x in parts[1:] if x != "kB"]
    return rows


def counters(stem, name):
    line = next(line for line in out(stem).splitlines() if line.split() and line.split()[0] == name)
    messages, rounds, sent, received = (int(x.replace(",", "")) for x in line.split()[1:5])
    return messages, rounds, sent, received, line.split()[5:] == ["True", "True"]


def test_frames_and_swaps():
    assert "sum 499500" in out("s01_pair") and "The sum of 0 to 999 is 499\\,500" in TEX
    assert out("s02_swap").count("exit codes [0, 0]") == 2
    assert "8,000,000 bytes each way, exit codes [1, 1]" in out("s03_swap_large")
    assert out("s03_swap_large").count("gave up after 3 s, still sending") == 2
    assert "the default send buffer is 16\\,kB" in TEX
    assert "64,000,000 bytes each way, exit codes [0, 0]" in out("s04_swap_fixed") and "up to 64 million bytes" in TEX


def test_mesh():
    text = out("s05_mesh")
    for rank in range(4):
        others = [r for r in range(4) if r != rank]
        assert f"rank {rank}: called {list(range(rank))}" in text and f"heard from {others}" in text


def test_broadcasts():
    assert counters("s07_bcast_tree", "star") == (3, 3, 3_000_000, 1_000_000, True)
    assert counters("s07_bcast_tree", "tree") == (3, 2, 2_000_000, 1_000_000, True)
    assert "two rounds where the star takes three" in TEX


def test_all_gather():
    assert counters("s08_allgather", "ring") == (12, 3, 3_000_000, 3_000_000, True)
    assert "Every rank sends three megabytes and receives three" in TEX


def test_all_reduces_at_four():
    assert counters("s13_ring", "star") == (6, 6, 3_000_000, 3_000_000, True)
    assert counters("s13_ring", "doubling") == (8, 2, 2_000_000, 2_000_000, True)
    assert counters("s13_ring", "ring") == (24, 6, 1_500_000, 1_500_000, True)
    assert "six rounds and 3\\,MB for the star, two rounds and 2\\,MB for recursive doubling, six rounds and 1.5\\,MB" in TEX
    assert "and 6, 8 and 24 messages" in TEX
    assert "messages at P = 4: {'star': 6, 'doubling': 8, 'ring': 24}" in out("s14_counts")


def test_doubling_at_three_and_folding():
    text = out("s11_doubling_three")
    assert "rank 1: KeyError: 3" in text and "rank 2: KeyError: 3" in text and "rank 0: ConnectionError: the other side closed the connection" in text
    world3 = out("s12_fold").split("world 4")[0]
    assert " doubling         4       3   2,000,000" in world3
    assert "two extra rounds and one extra copy" in TEX


def test_counts_table():
    rows = table("s14_counts", "    P")
    assert rows[1024][0] == 2046 and rows[1024][2] == 10 and rows[1024][4] == 2046
    assert rows[1024][5] < 2 and "never reach it" in TEX
    assert "At 1\\,024 the star needs 1\\,023 rounds, and the binomial tree needs ten" in TEX


def test_loopback_orderings():
    rows = table("s15_loopback", "     bytes")
    star, dbl, ring = rows[4000]
    assert star < dbl < ring and "At 4\\,kB the star is fastest" in TEX
    star, dbl, ring = rows[1_000_000]
    assert star < min(dbl, ring) and max(dbl, ring) / star < 2.5 and "with the star a little ahead" in TEX
    star, dbl, ring = rows[16_000_000]
    assert ring < min(star, dbl) and 0.35 < ring / star < 0.65 and "at 0.4 to 0.6 of the star's time" in TEX


def test_throttle():
    rows = table("s16_throttle", "     bytes")
    star, dbl, ring = rows[16_000_000]
    assert ring < dbl < star and 900 < star < 1200 and 380 < dbl < 500 and 260 < ring < 330
    assert "At 16\\,MB the star takes over a second, close to the 0.96\\,s" in TEX and 6 * 16e6 / 100e6 == 0.96
    assert "about 0.45\\,s, and the ring about 0.3\\,s, for 32 and 24\\,MB" in TEX
    star, dbl, ring = rows[1_000_000]
    assert ring < dbl and 2 < dbl - ring < 6 and "by 3 to 5\\,ms" in TEX
    rate = float(re.search(r"1 / b = ([\d.]+) MB/s", out("s16_throttle")).group(1))
    assert 78 < rate < 88 and "near 82\\,MB/s in this run" in TEX
    for line in out("s16_throttle").splitlines():
        m = re.match(r"\s*([\d,]+)\s+\w+: measured\s+([\d.]+) ms, model\s+([\d.]+) ms", line)
        if m and m.group(1) != "4,000":
            assert abs(float(m.group(3)) / float(m.group(2)) - 1) < 0.16, line


def test_model():
    rows = table("s17_model", "    P")
    assert rows[4][0] == 160 and "crossover at 160\\,kB" in TEX
    assert 5000 < rows[1024][0] < 5200 and "near 5\\,MB" in TEX
    assert round(rows[1024][3] / rows[1024][2]) == 4 and "four times slower than recursive doubling" in TEX
