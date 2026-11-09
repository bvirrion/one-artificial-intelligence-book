"""Each claim the prose makes about a run: the phrase is in the text, and the output agrees. Timings are read as ranges."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/distributed/11-storage.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # without the generated links


def out(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8")


def numbers(line):
    return [float(x) for x in re.findall(r"\d[\d,]*\.?\d*", line.replace(",", ""))]


def test_cold_warm():
    written, cold, warm = (numbers(line)[0] for line in out("s01_cold_warm").splitlines()[1:])
    assert written > 2 * cold and warm > 2 * cold and abs(written - warm) < 0.3 * warm
    assert "more than a factor of two" in TEX


def test_patterns():
    text = out("s02_patterns")
    seq = numbers(re.search(r"sequential.*", text)[0])
    rnd = numbers(re.search(r"random, 4 KiB .*", text)[0])
    as_gbs = numbers(re.search(r"random 4 KiB, as GB/s.*", text)[0])
    assert seq[1:] == [2.3, 6.1] and rnd[1:] == [349.4, 1.6] and as_gbs[1] == 0.012
    assert 150 <= seq[1] / as_gbs[1] <= 250
    assert "2.3\\,GB/s sequentially and a random 4\\,KiB read takes 349\\,$\\mu$s: 0.012\\,GB/s" in TEX
    assert "two hundred times slower" in TEX and "the same random read takes 1.6" in TEX


def test_small_files():
    rows = {line[:26].strip(): numbers(line[26:]) for line in out("s03_small_files").splitlines()[2:]}
    assert rows["write all"][:2] == [1221.6, 109.6] and rows["list and stat all"][:2] == [109.6, 0.1]
    assert rows["read all, shuffled, cold"][:2] == [7399.7, 2268.6] and rows["read all, shuffled, warm"][:2] == [217.2, 34.1]
    assert all(r[0] > 2 * r[1] for r in rows.values())
    assert "1.2\\,s against 0.11\\,s" in TEX and "7.4\\,s from small files against 2.3\\,s" in TEX and "217\\,ms against 34" in TEX


def test_fsync():
    plain, durable, replace = (numbers(line)[-1] for line in out("s04_fsync").splitlines()[2:])
    assert (plain, durable, replace) == (0.019, 2.277, 3.613) and 50 <= durable / plain <= 200 and replace > durable
    assert "0.019\\,ms" in TEX and "2.3\\,ms, about a hundred times more" in TEX and "3.6\\,ms" in TEX


def test_store():
    text = out("s05_store")
    assert "keys under ckpt/1   : ['ckpt/100', 'ckpt/100/r0'" in text and "b'new'" in text
    assert "{'put': 6, 'get': 2, 'list': 2" in text and "six puts, two gets and two listings" in TEX


def test_ranged():
    rows = {line[:25].strip(): numbers(line[25:]) for line in out("s06_ranged").splitlines()[3:]}
    assert rows["whole object"] == [1, 16.0, 13] and rows["ranged, 1 at a time"] == [64, 0.25, 669]
    assert rows["ranged, 4 in flight"][2] == 168 and rows["ranged, 16 in flight"][2] == 47
    assert "13\\,ms, moving 16\\,MiB" in TEX and "669\\,ms one at a time, 168 with 4 in flight and 47 with 16" in TEX


def test_no_rename_and_conditional():
    assert "finds 2 of 4 parts" in out("s07_no_rename") and "under ckpt/100/   : ['ckpt/100/r0', 'ckpt/100/r1']" in out("s07_no_rename")
    text = out("s08_conditional")
    assert "per round: [4]; rounds with exactly one: 0 of 20" in text and "per round: [1]; rounds with exactly one: 20 of 20" in text
    assert "all four write it and believe they created it, in every round" in TEX and "each of the 20 rounds" in TEX


def test_pfs():
    rows = [numbers(line) for line in out("s09_pfs").splitlines()[3:]]
    assert [r[1] for r in rows] == [1, 2, 4, 4, 4] and [r[2] for r in rows] == [6.4, 9.1, 10.7, 12.2, 16.0]
    assert "6.4\\,GB/s" in TEX and "reaches 16.0" in TEX


def test_storm():
    text = out("s10_storm")
    assert re.search(r"all at once, 8 s\s+0\s+6,000\s+275,999\s+6,000", text)
    assert re.search(r"all at once, 12 s\s+1,000\s+0\s+50,000\s+0", text)
    assert re.search(r"spread over 20 s, 8 s\s+1,000\s+0\s+50,000\s+0", text)
    assert 1000 * 50 * 0.0002 == 10 and 1000 * 50 / 20 == 2500 and 1 / 0.0002 == 5000
    assert "275\\,999 opens, five and a half times" in TEX and "6\\,000 restarts" in TEX and "2\\,500 opens a second, half" in TEX


def test_bill():
    text = out("s11_bill")
    assert re.search(r"one object per 4 KiB sample\s+26,843,545,600\s+2,087\s+134,218\s+107,374", text)
    assert re.search(r"1 MiB objects\s+104,857,600\s+2,087\s+524\s+419", text) and re.search(r"256 MiB shards\s+409,600\s+2,087\s+2\s+2", text)
    assert 45 <= 107_374 / 2_087 <= 55
    assert "\\$2\\,087 a month" in TEX and "\\$134\\,218" in TEX and "\\$107\\,374, fifty times" in TEX and "\\$524 once and \\$419" in TEX
