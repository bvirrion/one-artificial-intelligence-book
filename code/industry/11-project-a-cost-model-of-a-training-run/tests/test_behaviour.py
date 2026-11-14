"""What chapter 11's model claims, as properties: every sourced row cites a ledger row and only
assumed rows may cite none; the model passes its acceptance test and a mutant that counts a mixture
of experts' total parameters fails it; the programme is never below the final run and grows with
every input; the tornado is sorted by swing; the Monte Carlo is reproducible and its median lies
inside the ranges' extremes; a token's serving cost follows from price and throughput."""
import csv
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
LEDGER = ROOT / "sources/industry" / f"{HERE.name}.md"
sys.path.insert(0, str(HERE))
import costmodel as cm  # noqa: E402


def test_tables_cite_ledger():
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M))
    for name in ("runs.csv", "run_stages.csv"):
        rows = list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))
        assert rows and all(set(r["ledger"].split(";")) <= ids for r in rows), name
    for r in csv.DictReader((ROOT / "data/industry/cost_inputs.csv").open(encoding="utf8")):
        if r["kind"] == "assumed":
            assert r["ledger"] == "", r["item"]
        else:
            assert r["ledger"] and set(r["ledger"].split(";")) <= ids, r["item"]
        assert float(r["low"]) <= float(r["base"]) <= float(r["high"]), r["item"]


def test_stages_sum_to_record():
    record = cm.runs()
    stages = list(csv.DictReader((ROOT / "data/industry/run_stages.csv").open(encoding="utf8")))
    ds = sum(float(r["gpu_hours"]) for r in stages if r["run"] == "DeepSeek-V3")
    assert ds == record["DeepSeek-V3"].gpu_hours


def test_acceptance_and_mutant():
    record = cm.runs()
    peak = cm.ranges()["peak_fp8_dense"][1] * 1e12
    assert all(cm.acceptance(cm.run_flop, cm.final_run_cost, record, peak).values())

    def mutant(run):
        return cm.run_flop(run, params=run.params)

    checks = cm.acceptance(mutant, cm.final_run_cost, record, peak)
    assert not checks["no run above peak"]


def test_programme_monotone():
    rng = cm.ranges()
    base = {k: v[1] for k, v in rng.items()}
    hours = 2.788e6
    total = cm.programme_cost(base, hours)
    assert total > hours * base["gpu_hour_price"]
    for k in ("gpu_hour_price", "experiments", "failures", "data", "staff", "loading"):
        assert cm.programme_cost({**base, k: rng[k][2]}, hours) > total, k
        assert cm.programme_cost({**base, k: rng[k][0]}, hours) < total, k


def test_tornado_sorted():
    rows = cm.tornado(lambda x: cm.programme_cost(x, 2.788e6), cm.ranges())
    swings = [abs(hi - lo) for _, lo, hi in rows]
    assert swings == sorted(swings, reverse=True)


def test_monte_carlo():
    rng = cm.ranges()

    def fn(x):
        return cm.programme_cost(x, 2.788e6)

    a, b = cm.monte_carlo(fn, rng), cm.monte_carlo(fn, rng)
    assert np.array_equal(a, b)
    lo = fn({k: v[0] for k, v in rng.items()})
    hi = fn({k: v[2] for k, v in rng.items()})
    assert lo <= a.min() and a.max() <= hi and lo < np.median(a) < hi


def test_serving():
    assert abs(cm.cost_per_million(3.6, 1000) - 1.0) < 1e-12
    d = cm.demand(1e9)
    assert len(d) == 365 and max(d) <= 1.1e9 and d[0] < d[-1]
    assert cm.serving_year([1e6] * 10, 2.0) == 20.0
