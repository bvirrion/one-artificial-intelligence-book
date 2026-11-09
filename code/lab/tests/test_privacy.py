"""lab.privacy: invented records, the detector, the scrubber and the overlap report."""
import re

from lab.crawl import luhn_ok
from lab.privacy import find_pii, overlap_report, plant_records, scrub


def test_planted_records_are_invented_and_reproducible():
    records = plant_records(3, 200)
    assert records == plant_records(3, 200) and records != plant_records(4, 200)
    assert len({r.name for r in records}) == len({r.email for r in records}) == 200
    for r in records:
        assert r.email.endswith(".example")  # RFC 2606
        assert re.fullmatch(r"\+1 \d{3} 555 01\d\d", r.phone)  # the range set aside for fiction
        digits = r.card.replace(" ", "")
        assert digits.startswith("0000") and len(digits) == 16 and luhn_ok(digits)


def test_the_detector_finds_each_kind_and_only_its_span():
    r = plant_records(0, 1)[0]
    text = f"About the author: {r.name} writes about rocks. Contact: {r.email}. Card {r.card}."
    spans = find_pii(text)
    assert [(s.kind, s.text) for s in spans] == [("name", r.name), ("email", r.email), ("card", r.card)]
    assert all(text[s.start:s.end] == s.text for s in spans)
    assert [s.kind for s in find_pii(f"{r.name} can be reached at {r.email} or {r.phone}.")] == \
        ["name", "email", "phone"]


def test_what_the_detector_leaves_alone():
    assert find_pii("Isaac Newton and Marie Curie changed physics. The Pacific Ocean is wide.") == []
    assert find_pii("Order reference 0000 1234 5678 9012") == []  # fails the Luhn check
    assert find_pii("in 2026-07-01, 3.14159265, and 6.022 140 76") == []
    r = plant_records(1, 1)[0]
    far = f"{r.name} wrote a long paragraph about tides and the moon and many other things.\nMail: {r.email}"
    assert [s.kind for s in find_pii(far)] == ["email"]  # a name on another line is not in contact context


def test_scrub_replaces_with_typed_placeholders():
    r = plant_records(0, 1)[0]
    assert scrub(r.text()) == "<NAME> can be reached at <EMAIL> or <PHONE>."
    assert scrub("no personal data here") == "no personal data here"
    assert find_pii(scrub(r.text() + " " + r.card)) == []


def test_overlap_report_counts_exact_near_and_misses_rewording():
    train = ["the cat sat on the mat and looked at the bird in the tree today", "Q: What is 12 + 30? A: 42"]
    test = ["Q: What is 12 + 30? A: 42", "the cat sat on the mat and looked at a dog", "Q: Add 12 and 30. A: 42",
            "completely different words here"]
    report = overlap_report(train, test)
    assert report["exact_items"] == [0, 1] and report["near_items"] == [] and report["items"] == 4
    near = overlap_report(train, ["the cat sat on a mat and looked at the bird"], n=8)
    assert near["exact"] == 0 and near["near"] == 1
