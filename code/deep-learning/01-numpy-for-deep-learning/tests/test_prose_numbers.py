"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/deep-learning/01-numpy-for-deep-learning.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("returns 0.499 the first time you call it and 0.002 the second", "s07_view_bug", "mean 0.49897"),
    ("returns 0.499 the first time you call it and 0.002 the second", "s07_view_bug", "mean 0.00196"),
    ("returned $-1.14\\times10^{-13}$ as a squared distance", "s06_pairs_array", "smallest entry -1.14e-13"),
    ("371 entries of the matrix", "s06_pairs_array", "NaNs 371, on the diagonal 371"),
    ("488\\,MiB here", "s06_pairs_array", "peak   496 MiB"),
    ("needs 16\\,MiB", "s06_pairs_array", "peak    16 MiB"),
    ("Same first epoch, 0.1307", "s08_view_fix", "loss on fresh data 0.1307"),
    ("Same first epoch, 0.1307", "s07_view_bug", "loss on fresh data 0.1307"),
    ("falls to 0.0000 in six epochs", "s08_view_fix", "epoch 5  X.max()  2.55e+02  loss on fresh data 0.0000"),
    ("$10 - 20$ gives 246", "s13_uint8", "a - b as uint8: [246  10   0]"),
    ("the mean difference is 85.33 and not 6.67", "s13_uint8", "wrong: 85.33"),
    ("the mean difference is 85.33 and not 6.67", "s13_uint8", "right: 6.66"),
    ("stored as 0, 0 and $-1$", "s13_uint8", "grads [ 0  0 -1]"),
    ("printed as 7.28 TiB", "s15_memory_error", "Unable to allocate 7.28 TiB"),
    ("strides (8, 8)", "s10_strides", "strides (8, 8) writeable False"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase.replace("strides (8, 8)", "\\texttt{strides (8, 8)}") in TEX, f"prose no longer says: {phrase}"
    assert printed in out(step), f"{step} no longer prints: {printed}"


def test_a_few_hundred_times_faster():
    assert "gets the same answer a few hundred times faster" in TEX
    ratio = float(re.search(r"(\d+) times faster", out("s02_array")).group(1))
    assert 100 <= ratio <= 900


def test_sum_is_about_a_hundred_times_faster_than_either_loop():
    assert "about a hundred times faster than either loop" in TEX
    t = {m[0].strip(): float(m[1]) for m in re.findall(r"^(.+?)\s+([\d.]+) ns per element", out("s03_why"), re.M)}
    assert 30 <= t["list, index and add"] / t["a.sum()"] <= 400
    assert 30 <= t["array, index and add"] / t["a.sum()"] <= 400
    assert t["array, index and add"] > t["list, index and add"], "Reading an array is slower than reading a list"
    assert t["array, index only"] > t["array, index and add"] - t["array, index only"], "reading costs more than adding"


def test_traversal_gap_and_no_gap_for_sum():
    assert "about an order of magnitude between walking with the memory" in TEX
    t = {m[0].strip(): float(m[1]) for m in re.findall(r"^(. order, .+?)\s+([\d.]+) ns per element", out("s11_traversal"), re.M)}
    assert 5 <= t["C order, slice by columns"] / t["C order, slice by rows"] <= 40
    assert 5 <= t["F order, slice by rows"] / t["F order, slice by columns"] <= 40
    assert t["C order, sum(axis=0)"] / t["C order, sum(axis=1)"] < 2 and t["C order, sum(axis=1)"] / t["C order, sum(axis=0)"] < 2


def test_float32_half_the_memory_and_about_half_the_time():
    assert "takes half the memory and about half the time" in TEX
    a, b = [float(x) for x in re.findall(r"one matmul ([\d.]+) s", out("s12_dtype"))]
    assert 1.4 <= a / b <= 3.0


def test_einsum_more_than_a_factor_of_ten():
    assert "by more than a factor of 10" in TEX
    t = dict(re.findall(r"^(\S.*?)\s+([\d.]+) s$", out("s16_einsum"), re.M))
    assert float(t["einsum"]) / float(t["matmul"]) > 10


def test_regression_summary():
    printed = out("s14_broadcast_bug")
    assert "w 0.000  b 1.037" in printed and "loss 8.287" in printed and "variance of y 8.287" in printed
    assert "w 2.993" in printed
