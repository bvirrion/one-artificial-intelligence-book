"""What chapter 2's steps claim, as properties of their functions: every table row cites a ledger row; the winners'
series takes the lowest error of each year from the allowed entries; the halving time of an exact geometric series
is recovered; the top-k error falls with k and is zero at k = classes; the mixed series flags 2012. A mutant top-k
that takes the lowest scores must fail."""
import contextlib
import csv
import io
import re
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STEPS = HERE / "steps"
LEDGER = ROOT / "sources/industry" / f"{HERE.name}.md"


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(STEPS / name), run_name="test")


def test_tables_cite_ledger():
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M))
    for name in ("ilsvrc.csv", "spread.csv", "headline.csv"):
        rows = list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))
        assert rows and all(r["ledger"] in ids for r in rows), name


def test_winners():
    s = step("s03_ilsvrc.py")
    w, o = s["winners"](s["rows"]), s["winners"](s["rows"], outside=True)
    assert list(w) == list(range(2010, 2018)) and all(o[y] <= w[y] for y in w)
    for year, err in w.items():
        assert err == min(r["top5"] for r in s["rows"] if r["year"] == year and r["outside_data"] == "no")
    assert o[2012] < w[2012] and o[2014] == w[2014]


def test_halving_time_of_geometric_series():
    s = step("s05_fixed.py")
    series = {2000 + t: 0.4 * 0.5 ** (t / 1.5) for t in range(8)}
    assert abs(s["halving_time"](series) - 1.5) < 1e-9


def topk_properties(top_k_error):
    rng = np.random.default_rng(1)
    scores, labels = rng.random((300, 10)), rng.integers(0, 10, 300)
    errs = [top_k_error(scores, labels, k) for k in range(1, 11)]
    exact = np.mean(scores.argmax(1) != labels)
    return all(a >= b for a, b in zip(errs, errs[1:], strict=False)) and errs[-1] == 0 and abs(errs[0] - exact) < 1e-12


def test_topk():
    s = step("s06_topk.py")
    assert topk_properties(s["top_k_error"])
    assert s["top_k_error"](s["scores"], s["y"][s["test"]], 1) == 1 - s["model"].score(s["X"][s["test"]], s["y"][s["test"]])


def test_mutant_topk_fails():
    def lowest(scores, labels, k):  # the mutant: the k lowest scores instead of the highest
        best = np.argsort(scores, axis=1)[:, :k]
        return 1 - (best == labels[:, None]).any(axis=1).mean()

    assert not topk_properties(lowest)


def test_mixed_series_flags_2012():
    s = step("s04_mixed.py")
    assert s["series"][2012] > s["series"][2011] and s["paper"]["measure"] == "top-1"
    assert step("s03_ilsvrc.py")["series"][2012] < s["series"][2011]


def test_prototypes_fixed_and_statistics_rise():
    s = step("s01_rules_vs_data.py")
    assert len(set(s["test"]) & set(s["pool"])) == 0 and len(s["test"]) == 797
    assert s["statistical"](1000) > s["statistical"](50) > s["hand"]
