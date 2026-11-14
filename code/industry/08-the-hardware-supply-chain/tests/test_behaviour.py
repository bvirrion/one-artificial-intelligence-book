"""What chapter 8's steps claim, as properties: every table row cites a ledger row; the shares of
one stage, basis and period add up to 100 within rounding; the index is 10,000 for one firm and
10,000/n for n equal firms, and its range brackets every split of "Others"; TPP halves a rate
quoted with sparsity; facility power scales with GPUs and PUE. A mutant index that sums the
shares instead of their squares must fail."""
import contextlib
import csv
import io
import re
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
LEDGER = ROOT / "sources/industry" / f"{HERE.name}.md"


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def test_tables_cite_ledger():
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M))
    for name in ("supply.csv", "power.csv", "datacentre_chips.csv", "export_rules.csv",
                 "export_caps.csv"):
        rows = list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))
        assert rows and all(r["ledger"] in ids for r in rows), name


def test_groups_sum_to_100():
    s = step("s02_hhi.py")
    for key, g in s["groups"].items():
        if g[0]["share"] is not None:
            assert 98 <= sum(r["share"] for r in g) <= 102, key


def is_hhi(index):
    one = index([100])[0] == 10_000
    equal = all(abs(index([100 / n] * n)[0] - 10_000 / n) < 1e-6 for n in (2, 4, 5))
    return one and equal


def test_hhi():
    s = step("s02_hhi.py")
    assert is_hhi(s["hhi"])

    def mutant(shares, others=0.0):  # sums the shares: 100 for every market
        return sum(shares), sum(shares) + others

    assert not is_hhi(mutant)
    named, others = [73, 7, 5, 4, 3], 7
    low, high = s["hhi"](named, others)
    for k in range(1, 8):  # Others split into k equal firms
        split = s["hhi"]([others / k] * k)[0]
        assert low <= low + split <= high


def test_tpp():
    s = step("s06_controls.py")
    sparse = {"tflops_16bit": "1979", "with_sparsity": "yes"}
    dense = {"tflops_16bit": "989.5", "with_sparsity": "no"}
    assert s["tpp"](sparse) == s["tpp"](dense) == 15_832
    assert s["tpp"]({"tflops_16bit": "300", "with_sparsity": "no"}) == 4800  # the rule's example


def test_site_scales():
    s = step("s05_site.py")
    mw1, twh1 = s["site"](1000, 1.2)
    mw2, twh2 = s["site"](2000, 1.2)
    assert abs(mw2 - 2 * mw1) < 1e-9 and abs(twh1 - mw1 * 8760 / 1e6) < 1e-12
    assert s["site"](1000, 1.3)[0] > mw1
