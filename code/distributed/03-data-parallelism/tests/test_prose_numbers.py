"""Each claim the prose makes about a run: the phrase is in the text, and the output agrees. Timings are checked as ranges or
orderings only, since the measured steps are recaptured on a quiet machine."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/distributed/03-data-parallelism.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # without the generated links
OUT = HERE / "outputs"


def out(stem):
    return (OUT / f"{stem}.txt").read_text(encoding="utf8")


def number(stem, pattern):
    return float(re.search(pattern, out(stem)).group(1))


def test_mean_of_means():
    assert number("s01_mean_of_means", r"mean of means - whole\|\s+(\S+)") < number("s01_mean_of_means", r"spacing at \|whole\| max\s+(\S+)")
    assert "37,376 gradient entries" in out("s01_mean_of_means") and "The model has 37\\,376 parameters, about 150\\,kB" in TEX
    assert round(number("s02_unequal", r"mean of means: relative error (\S+)") * 100) == 47 and "is 47\\,\\% away" in TEX
    assert number("s02_unequal", r"weighted by size: relative error (\S+)") < 1e-6
    assert "five times as much" in TEX and (1 / 16) / (1 / 80) == 5


def test_group_and_wrap():
    assert out("s03_group").count("sum of the ranks 6") == 4
    text = out("s04_wrap")
    world2, world4 = text.split("world 4")
    assert len(set(re.findall(r"weights (\w+)", world2))) == 1 and len(set(re.findall(r"weights (\w+)", world4))) == 1
    assert re.findall(r"weights (\w+)", world2)[0] != re.findall(r"weights (\w+)", world4)[0]
    assert "two ranks end with other weights than four" in TEX


def test_against_one():
    rows = {int(r.split()[0]): [float(x) for x in r.split()[1:]] for r in out("s05_against_one").splitlines()[2:]}
    assert all(row[1] < 3e-6 and row[2] < 3e-6 for row in rows.values()) and "within a few millionths" in TEX
    assert rows[1][2] == rows[10][2] and rows[1][1] < rows[20][1] == rows[20][2] and "within twenty" in TEX
    assert rows[50][1:] == rows[100][1:] and "does not grow further in these 100 steps" in TEX
    assert 2 ** -21 * 1.0 == 4.76837158203125e-07 and 4 <= rows[1][0] < 8 and "{4.77e-7}" in TEX


def test_construction_and_backward():
    lines = out("s06_ctor").splitlines()[1:]
    befores = {re.search(r"weights (\w+) before", line).group(1) for line in lines}
    afters = {re.search(r"wrap, (\w+) after", line).group(1) for line in lines}
    assert len(befores) == 4 and len(afters) == 1 and afters <= befores
    assert out("s07_when").count("the mean of all four 0.00e+00") == 4 and "equal here to the bit" in TEX
    assert "head.bias, head.weight, attention.value.weight" in out("s07_when")


def test_buckets_and_no_sync():
    text = out("s08_buckets")
    assert "bucket_cap_mb=None, entries per all-reduce, steps apart: 37376 | 37376 | 37376 |" in text
    assert "37376 | 16896 3072 17408 | 16896 3072 17408 |" in text
    assert "of 16\\,896, 3\\,072 and 17\\,408 entries" in TEX
    assert int(0.01 * 2**20 / 4) == 2621 and "under a cap of about 2\\,600" in TEX
    assert "[0, 0, 0, 1]" in out("s09_no_sync") and "[1, 2, 3, 4]" in out("s09_no_sync")


def test_buffers():
    on, off = (re.findall(r"[+-]\d\.\d{4}", line) for line in out("s10_buffers").splitlines()[1:])
    assert on[0] == off[0] and len(set(on)) == 4 and len(set(off)) == 4
    assert "Rank 0's value is the same in both runs" in TEX


def test_unused_and_cost():
    assert out("s11_unused").count("completed 1 of 3 steps, then RuntimeError") == 2
    assert out("s12_find_unused").count("completed 3 of 3 steps, error None") == 2
    ratio = number("s13_unused_cost", r"\(([\d.]+) times\)")
    assert 0.8 < ratio < 1.3 and "the ratio was 0.99, 1.10 and 1.14" in TEX
    assert "seven parameters" in TEX


def test_uneven_and_join():
    text = out("s14_uneven")
    assert "rank 0: 2 of 2 steps, finished" in text and text.count("Timed out waiting 5000ms") == 3
    assert "PyTorch's default timeout for gloo is 30 minutes" in TEX
    joined = out("s15_join")
    assert joined.count("finished") == 4 and len(set(re.findall(r"weights (\w+)", joined))) == 1
