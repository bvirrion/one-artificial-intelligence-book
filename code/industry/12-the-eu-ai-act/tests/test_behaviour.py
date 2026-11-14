"""What chapter 12's steps claim, as properties: every table row cites a ledger row; the date of
entry into force follows the article's rule; dates counted from publication are early and the
article's own dates are not; the stated compute is compared on the right side of each line; the
estimates of a dense model agree and a mixture of experts' two readings differ by its ratio of
parameters. A mutant estimate that drops the utilisation must break the agreement."""
import contextlib
import csv
import io
import re
import runpy
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
LEDGER = ROOT / "sources/industry" / f"{HERE.name}.md"


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def test_tables_cite_ledger():
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M))
    for name in ("ai_act_dates.csv", "ai_act_texts.csv", "gpai_estimation.csv", "gpai_peaks.csv"):
        rows = list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))
        assert rows and all(set(r["ledger"].split(";")) <= ids for r in rows), name


def test_dates():
    s = step("s01_dates.py")
    assert s["in_force"] == date(2024, 8, 1)
    w = step("s02_wrong_origin.py")
    for name, months in w["OFFSETS"].items():
        assert w["add_months"](w["origin"], months) < w["stated"][name]
    for r in s["rows"]:
        if r["applies_enacted"] and r["applies_amended"]:
            assert r["applies_amended"] > r["applies_enacted"]


def test_estimates():
    s = step("s04_estimate.py")
    rows = {r["model"]: r for r in s["load"]("gpai_estimation.csv")}
    dense = s["estimates"](rows["LLaMA-65B"])
    assert max(dense.values()) / min(dense.values()) < 1.05
    moe = s["estimates"](rows["DeepSeek-V3"])
    ratio = moe["6PD, all parameters"] / moe["6PD, active parameters"]
    assert abs(ratio - 671 / 37) < 1e-9
    assert "hardware, 8-bit peak" not in s["estimates"](rows["Llama 3.1 405B"])

    def mutant(r):
        return {k: v / s["U"] if k.startswith("hardware") else v for k, v in s["estimates"](r).items()}

    m = mutant(rows["LLaMA-65B"])
    assert max(m.values()) / min(m.values()) > 1.5


def test_threshold_sides():
    s = step("s03_threshold.py")
    above = [r["model"] for r in s["rows"] if r["stated_flop"] and float(r["stated_flop"]) > s["PRESUMPTION"]]
    assert above == ["Llama 3.1 405B"]
