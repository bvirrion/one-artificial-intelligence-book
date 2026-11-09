"""Exercise 8: a test on data. No window of the validation documents may also appear in the training documents. One
paragraph is planted in both."""
import hashlib

from lab.data import DATA

docs = [d for d in (DATA / "one_course_sample.txt").read_text(encoding="utf8").split("\n\n") if d.strip()]
cut = int(0.9 * len(docs))


def shingles(text, n=64):
    return {hashlib.sha256(text[i:i + n].encode()).hexdigest() for i in range(0, max(1, len(text) - n + 1), 16)}


def test_no_leak(train, val):
    seen = set().union(*(shingles(d) for d in train))
    leaked = [i for i, d in enumerate(val) if shingles(d) & seen]
    assert not leaked, f"validation documents also in training: {leaked}"


planted = docs[:cut] + [docs[cut + 3]]
for label, train, val in (("as split", docs[:cut], docs[cut:]), ("one planted", planted, docs[cut:])):
    try:
        test_no_leak(train, val)
        print(f"{label:12s} {len(train)} training and {len(val)} validation documents: no leak")
    except AssertionError as error:
        print(f"{label:12s} {error}")
