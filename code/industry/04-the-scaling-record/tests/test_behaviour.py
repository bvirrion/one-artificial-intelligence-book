"""What chapter 4's steps claim, as properties: every table row cites a ledger row; the 6PD rule is within 25 %
of every stated compute; active parameters never exceed total; the doubling-time fit recovers a known doubling
on generated rows; the largest-per-year pick keeps the largest; price-performance is peak over price. A mutant
fit that takes natural logs must fail. The check of the derived Epoch table against the raw download is
reference: CI has no download cache."""
import contextlib
import csv
import io
import re
import runpy
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
LEDGER = ROOT / "sources/industry" / f"{HERE.name}.md"
RAW = ROOT / ".data-cache/industry/epoch_notable_ai_models_2026-11-13.csv"


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def test_tables_cite_ledger():
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M))
    for name in ("models.csv", "accelerators.csv", "epoch_models.csv"):
        rows = load(name)
        assert rows and all(r["ledger"] in ids for r in rows), name


def test_rule_close_to_statements():
    s = step("s02_estimate.py")
    stated = [r for r in s["rows"] if r["parameters"] and r["tokens"] and r["stated_flop"]]
    assert len(stated) == 5
    for r in stated:
        assert 0.75 < s["six_pd"](r["parameters"], r["tokens"]) / r["stated_flop"] < 1.25, r["model"]


def test_active_not_above_total():
    s = step("s04_active.py")
    for r in s["rows"]:
        if r["active"]:
            assert r["active"] < r["parameters"]
    assert abs(s["total"] / s["active"] - 671 / 37) < 1e-9


def generated(months, n=200, seed=0):
    rng = np.random.default_rng(seed)
    start = date(2012, 1, 1)
    rows = []
    for i in range(n):
        d = start + timedelta(days=int(i * 5000 / n))
        years = (d - start).days / 365.2425
        rows.append({"date": d.isoformat(), "compute": str(1e18 * 2 ** (12 * years / months) * 2 ** rng.normal())})
    return rows


def test_fit_recovers_doubling():
    fit = step("s05_trend.py")["doubling_months"]
    assert abs(fit(generated(6.0)) - 6.0) < 0.3
    assert abs(fit(generated(20.0)) - 20.0) < 2.0


def test_mutant_natural_log_fails():
    def mutant(rows):  # the mutant: natural log in place of log2
        t = np.array([date.fromisoformat(r["date"]).toordinal() / 365.2425 for r in rows])
        return 12 / np.polyfit(t, np.log([float(r["compute"]) for r in rows]), 1)[0]

    assert abs(mutant(generated(6.0)) - 6.0) > 1.0


def test_top_per_year_keeps_largest():
    s = step("s06_selection.py")
    top = s["top_per_year"](s["rows"])
    for y in {r["date"][:4] for r in s["rows"]}:
        year = sorted((float(r["compute"]) for r in s["rows"] if r["date"][:4] == y), reverse=True)
        picked = sorted((float(r["compute"]) for r in top if r["date"][:4] == y), reverse=True)
        assert picked == year[:3]


def test_price_performance():
    s = step("s08_hardware.py")
    for r, ppd in zip(s["rows"], s["per_dollar"], strict=True):
        assert ppd == pytest.approx(2 * int(r["cuda_cores"]) * float(r["boost_ghz"]) * 1e9 / float(r["launch_price_usd"]))


@pytest.mark.reference
def test_derived_matches_download():
    if not RAW.exists():
        pytest.skip("no download cache")
    raw = list(csv.DictReader(RAW.open(encoding="utf8")))
    kept = [r for r in raw if r.get("Training compute (FLOP)") and r.get("Publication date", "") >= "2010-01-01"]
    assert len(raw) == 1092 and len(kept) == len(load("epoch_models.csv")) == 481
