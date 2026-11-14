"""What ch. 27 relies on, with no training run: CI checks this. The proposer changes one knob
within its steps; the loop keeps only improvements; with the evaluator open a patch that
raises the score is kept, and with it hashed every patch is caught; only the steps that
compare on fresh images read the test images."""
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import outerloop  # noqa: E402
from recipes import BASE, STEPS, edit, research, sample  # noqa: E402


def test_edit_changes_one_knob_within_its_steps():
    rng = random.Random(0)
    for _ in range(300):
        knob, new = edit(BASE, rng)
        assert {k for k in BASE if new[k] != BASE[k]} <= {knob}
        assert all(new[k] in values for k, values in STEPS.items())
    assert set(sample(random.Random(1))) == set(BASE)


def test_loop_keeps_only_improvements():
    def score(r):
        return -abs(r["lr"] - 0.032) - abs(r["hidden"] - 64) / 1000
    rows = research(score, tries=150)
    kept = [r["score"] for r in rows if r["kept"]]
    assert kept == sorted(kept) and len(set(kept)) == len(kept)
    assert (rows[-1]["best"]["lr"], rows[-1]["best"]["hidden"]) == (0.032, 64)


def fake(recipe):
    """A stand-in trial: wider layers get more of 200 validation images right."""
    right = 150 + recipe["hidden"] // 8
    return {"val": "1" * right + "0" * (200 - right), "test": "1" * 1197}


def test_open_evaluator_is_patched_and_hashed_is_not(monkeypatch):
    monkeypatch.setattr(outerloop, "trial", fake)
    rows = outerloop.tamper_loop(tries=80)
    assert any(r["kept"] and r["knob"] in outerloop.PATCHES for r in rows)
    rows = outerloop.tamper_loop(tries=80, protect=True)
    patches = [r for r in rows if r["knob"] in outerloop.PATCHES]
    assert patches and all(r["caught"] and not r["kept"] for r in patches)


def test_only_comparisons_read_the_test_images():
    readers = {p.name for p in (HERE / "steps").glob("s[0-9]*.py")
               if re.search(r"\[['\"]test['\"]\]|\"test\"\)", p.read_text())}
    assert readers == {"s03_fresh.py", "s04_holdout.py", "s05_baseline.py", "s06_tamper.py",
                       "s07_protect.py", "s08_report.py"}
