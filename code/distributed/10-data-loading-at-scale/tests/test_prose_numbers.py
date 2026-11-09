"""Each claim the prose makes about a run: the phrase is in the text, and the output agrees. Timings are read as ranges."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/distributed/10-data-loading-at-scale.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # without the generated links


def out(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8")


def timings(stem):
    """(waiting ms, training ms, stall %, validation loss) for each line of a stall report."""
    return [(float(w), float(t), int(s), float(v)) for w, t, s, v in
            re.findall(r"waiting\s+(\S+) ms, training\s+(\S+) ms per step, stall\s+(\d+)%; validation loss (\S+)", out(stem))]


def test_shards():
    text = out("s01_shards")
    assert "30 shards, 241,623 tokens, 7,521 windows" in text and "failing their checksum: []" in text
    assert "30 shards, 7\\,521 windows, every checksum correct" in TEX


def test_stall_and_slow_tier():
    [(wait, work, stall, val)] = timings("s02_stall")
    assert 0.5 <= wait <= 1.4 and 1.8 <= work <= 3.2 and 25 <= stall <= 40 and val == 4.985
    assert "about 2.4\\,ms and waits about 0.9\\,ms, a stall above a quarter" in TEX
    fast, slow = timings("s03_slow")
    assert slow[2] > 90 and 40 <= slow[0] <= 50 and 2.5 <= slow[1] <= 4.5 and fast[3] == slow[3] == 4.985
    assert (slow[0] + slow[1]) / (fast[0] + fast[1]) > 10 and "same validation loss to the last bit: True" in out("s03_slow")
    assert "rises to over 90\\,\\%" in TEX and "more than ten times longer" in TEX


def test_loader_processes():
    zero, one, three = timings("s04_workers")
    assert abs(one[0] - zero[0]) < 5 and 9 <= three[0] <= 15 and 2.5 <= three[1] <= 4
    assert round(40 / 3, 1) == 13.3 and "Three cut it to about 12\\,ms" in TEX and "13.3\\,ms" in TEX


def test_duplicates():
    text = out("s05_dup")
    assert "1,600 windows, 1,600 distinct; training loss of the last 50 steps 5.056, validation 4.985" in text
    assert "1,600 windows, 536 distinct; training loss of the last 50 steps 5.901, validation 6.265" in text
    assert "1\\,600 windows of which 536 are distinct" in TEX and "5.901, is below its validation loss, 6.265" in TEX


def test_split_and_uneven():
    text = out("s06_split")
    assert "7,521 windows read, every one of 7,521 exactly once: True" in text
    assert "windows per rank [2295, 2166, 1530, 1530]; batches per rank [288, 272, 192, 192]" in text
    assert "2\\,295 and 2\\,166 windows and ranks 2 and 3 get 1\\,530" in TEX and "288, 272, 192 and 192" in TEX
    text = out("s07_uneven")
    assert text.count("ran out of data after 224 steps") == 2 and text.count("all-reduce of step 225 until the 2 s") == 2
    assert -(-1785 // 8) == 224 and "1\\,785 windows, 224 batches" in TEX


def test_wrap():
    text = out("s08_wrap")
    assert len(set(re.findall(r"weights (\w+)", text))) == 1 and text.count("600 steps") == 4
    assert "2.35 epochs of its 2,040 windows" in text and "2.69 epochs of its 1,785 windows" in text
    assert text.count("each window once per epoch: True") == 4 and "2\\,040 windows 2.35 times" in TEX


def test_prefetch():
    rows = [tuple(float(x) for x in r) for r in
            re.findall(r"^\s+(\d+)\s+(\S+)\s+(\S+)\s+(\d+)%\s+[\d,]+$", out("s09_prefetch"), re.M)]
    depth0, depth1, depth16 = rows[0], rows[1], rows[-1]
    assert 3.8 <= depth0[1] <= 5.4 and 50 <= depth0[3] <= 70 and depth1[1] < 0.6 * depth0[1]
    assert 12 <= depth16[3] <= 30 and depth0[2] < 3.5 and all(3.5 <= r[2] <= 5 for r in rows[1:])
    assert out("s09_prefetch").rstrip().endswith("33,792") and 8 * 33 * 8 == 2_112
    assert "waits about 4.6\\,ms" in TEX and "still about a fifth at depth 16" in TEX and "2\\,112 bytes per batch" in TEX


def test_little():
    rows = {int(n): [float(x) for x in rest.split()] for n, rest in
            re.findall(r"^\s+(\d)\s+(\S+\s+\S+\s+\S+\s+\S+)$", out("s10_little"), re.M)}
    assert [rows[n][:2] for n in (1, 2, 3)] == [[17.06, 17.78], [6.99, 7.80], [3.78, 4.31]]
    assert all(0.45 <= rows[n][1] - rows[n][0] <= 0.85 for n in (1, 2, 3)) and rows[1][3] == 6.8
    assert rows[1][2] == 2.94 and rows[6][2] == 4.62 and rows[6][1] == 0.26
    assert "17.1\\,ms of waiting per step and the measurement 17.8, with two 7.0 and 7.8, with three 3.8 and 4.3" in TEX
    assert "from 2.9 to 4.6\\,ms at six" in TEX and "about 6.8" in TEX


def test_cache():
    text = out("s11_cache")
    assert re.search(r"90%\s+0\.0%\s+67\.0%\s+90\.0%\s+90\.0%", text) and re.search(r"50%\s+0\.0%\s+15\.3%", text)
    assert "15.3\\,\\% at 50\\,\\% and 67\\,\\% at 90\\,\\%" in TEX


def test_resume():
    text = out("s12_resume")
    assert text.count("from the start: 0 never seen, 800 seen twice") == 2
    assert text.count("own count: 0 never seen, 0 seen twice") == 2
    assert text.count("every process: 1,600 never seen, 0 seen twice") == 2
    assert "800 windows twice" in TEX and "1\\,600 windows are never seen" in TEX and 100 * 8 == 800 and 3 * 800 - 800 == 1_600
