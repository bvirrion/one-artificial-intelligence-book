"""What chapter 3's steps claim, as properties: every table row cites a ledger row and the releases are in date
order; a gap is never negative; generated per-digit accuracy rises with size; exact match never rises with k and
equals p ** k under independence; a shared difficulty puts exact match above p ** k at small sizes. A mutant
exact match that scores any digit right (instead of all) must fail. The base-model test is reference."""
import contextlib
import csv
import io
import re
import runpy
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
LEDGER = ROOT / "sources/industry" / f"{HERE.name}.md"


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def test_tables_cite_ledger():
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M))
    for name in ("releases.csv", "arxiv_transformer.csv"):
        rows = list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))
        assert rows and all(r["ledger"] in ids for r in rows), name
    rows = step("s01_releases.py")["rows"]
    assert [r["date"] for r in rows] == sorted(r["date"] for r in rows)


def test_gaps_positive():
    s = step("s02_gaps.py")
    for r in s["rows"]:
        if r["builds_on"]:
            assert s["months"](s["by_item"][r["builds_on"]]["date"], r["date"]) > 0


def monotone_in_k(exact, right):
    scores = np.array([exact(right, k) for k in range(1, 9)])
    return bool((np.diff(scores, axis=0) <= 0).all())


def test_generated_family():
    s = step("s04_exact.py")
    right = s["answers"]()
    assert (np.diff(s["per_digit"](s["SIZES"])) > 0).all()
    assert monotone_in_k(s["exact"], right)
    p = right.mean(axis=(1, 2))
    assert np.abs(s["exact"](right, 8) - p ** 8).max() < 0.03


def test_mutant_exact_fails():
    s = step("s04_exact.py")

    def any_digit(right, k):  # the mutant: a problem counts if any of its first k digits is right
        return right[:, :, :k].any(axis=2).mean(axis=1)

    assert not monotone_in_k(any_digit, s["answers"]())


def test_shared_difficulty_lifts_exact_match():
    s = step("s05_metric.py")
    right = s["answers"](spread=1.5)
    p = right.mean(axis=(1, 2))
    assert (s["exact"](right, 8)[:6] > p[:6] ** 8).all()


@pytest.mark.reference
def test_icl_score_is_a_log_probability():
    s = step("s07_icl.py")
    logp, top1 = s["score"](s["tasks"][0], 1)
    assert logp < 0 and 0 <= top1 <= 1
