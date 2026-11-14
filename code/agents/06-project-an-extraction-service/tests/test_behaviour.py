"""What chapter 6's steps claim without the model: the generator is seeded and its labels are in
its documents; the splits are by family; the regular expressions score what s02 prints; the window
check refuses exactly the long e-mails; the checks name the fields they reject; the month-first rule
reads a slash date month first; a refusal scores no field."""
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from docs import FIELDS, NEW_FAMILIES, TRAIN_FAMILIES, documents, label, render, splits  # noqa: E402
from extractor import ANSWER, WINDOW, as_record, fits, prompt  # noqa: E402
from lab.harness import Item, json_fields  # noqa: E402
from patterns import regex_extract  # noqa: E402
from service import bad_fields, problems  # noqa: E402

TRAIN, DEV, TEST = splits()


def test_documents_are_seeded_per_document():
    assert documents(5, TRAIN_FAMILIES, "dev") == DEV[:5]
    assert documents(3, TRAIN_FAMILIES, "x") != documents(3, TRAIN_FAMILIES, "y")


def test_splits_are_by_family():
    assert (len(TRAIN), len(DEV), len(TEST)) == (8000, 500, 500)
    assert {f for _, _, f in TRAIN + DEV} == set(TRAIN_FAMILIES)
    counts = Counter(f for _, _, f in TEST)
    assert counts["invoice"] + counts["chat"] == 163


def test_each_family_writes_the_record():
    r = label(random.Random(7))
    for family in ("email", "letter", "invoice"):
        text = render(r, family, random.Random(0))
        assert r["shipment"] in text and r["origin"] in text and str(r["weight"]) in text
    assert r["shipment"].lower() in render(r, "chat", random.Random(0))


def test_invoice_dates_are_month_first():
    r = {**label(random.Random(1)), "date": "2026-04-03"}
    assert "04/03/2026" in render(r, "invoice", random.Random(0))
    assert "03/04/2026" in render(r, "email", random.Random(0))


def test_regex_baseline_numbers():
    mean = sum(regex_extract(t)[f] == r[f] for t, r, _ in DEV for f in FIELDS) / 4000
    pieces = sum(regex_extract(t)["pieces"] == r["pieces"] for t, r, _ in DEV) / 500
    assert (round(mean, 3), round(pieces, 3)) == (0.955, 0.748)
    new = [d for d in TEST if d[2] in NEW_FAMILIES]
    assert sum(regex_extract(t)["origin"] == r["origin"] for t, r, _ in new) == 0


def test_window_check_refuses_only_long_emails():
    long = [d for d in DEV + TEST if not fits(d[0])]
    assert len(long) == 6 and {f for _, _, f in long} == {"email"}
    assert all(len(prompt(t, "destination")) + ANSWER > WINDOW for t, _, _ in long)


def test_checks_name_the_bad_fields():
    good = dict(TEST[0][1])
    assert problems(good) == []
    assert bad_fields({**good, "date": "2026-02-30"}) == ["date"]
    assert bad_fields({**good, "destination": good["origin"]}) == ["destination"]
    assert set(bad_fields({**good, "weight": "4x", "carrier": "Quigore"})) == {"carrier", "weight"}


def test_as_record_reads_integers():
    answers = {"weight": ("575", -0.1), "pieces": ("3a", -2.0), "origin": ("Bern", 0.0)}
    assert as_record(answers) == {"weight": 575, "pieces": "3a", "origin": "Bern"}


def test_a_refusal_scores_no_field():
    item = Item("a", "text", TEST[0][1])
    grader = json_fields(list(FIELDS))
    assert grader.grade(item, json.dumps({"status": "invalid"})).score == 0.0
    assert grader.grade(item, json.dumps(TEST[0][1])).score == 1.0
