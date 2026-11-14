"""Behaviour of chapter 25's helpers, with no model: the catalogue is new to READER and
seeded; a month changes exactly a tenth of it, values only; a packed prompt fits the window
and keeps the passages in order; the index finds each question's passage; TUNED's pairs and
run names are what the chapter says."""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from catalogue import CATALOGUE, REWORDED, TRAINED, index, month, pack, reworded  # noqa: E402
from lab.reader import LONGEST, WINDOW, encode, fact_world, passages, prompt  # noqa: E402
from tune import CONFIG, facts, pair, stem  # noqa: E402


def test_catalogue_is_new_and_seeded():
    assert len(CATALOGUE) == 400 and len({f.town for f in CATALOGUE}) == 100
    assert not {f.town for f in CATALOGUE} & TRAINED
    assert CATALOGUE == [f for f in fact_world(25, 110) if f.town not in TRAINED][:400]


def test_every_question_encodes_in_both_wordings():
    for f in CATALOGUE:
        assert encode(prompt(f.question(), [])) and encode(prompt(reworded(f), []))
    assert set(REWORDED) == {f.relation for f in CATALOGUE}


def test_a_month_changes_a_tenth_values_only():
    now = month(CATALOGUE)
    assert now == month(CATALOGUE)
    diff = [(a, b) for a, b in zip(now, CATALOGUE, strict=True) if a != b]
    assert len(diff) == 40
    assert all(a.town == b.town and a.relation == b.relation for a, b in diff)
    assert sum(a != b for a, b in zip(month(CATALOGUE, 0.3), CATALOGUE, strict=True)) == 120


def test_pack_fits_and_keeps_order():
    texts = passages(CATALOGUE)
    for f in CATALOGUE[:50]:
        kept = pack(f.question(), texts)
        assert kept == texts[:len(kept)] and 1 <= len(kept) <= 9
        assert len(encode(prompt(f.question(), kept))) <= WINDOW - LONGEST


def test_index_finds_each_passage():
    store = index(CATALOGUE)
    for f in CATALOGUE:
        hits = store.search(f.question(), 2, mode="lexical")
        assert f.passage() in [c.text for c in hits]


def test_tuned_pairs_and_names():
    rng = random.Random(0)
    known, world = facts(CONFIG), fact_world(0)
    closed = [pair(rng, CONFIG, known, world) for _ in range(300)]
    plain = [(p, a) for p, a in closed if p.startswith("Q:")]
    assert 0.6 < len(plain) / len(closed) < 0.8
    assert all(not a.lstrip().startswith("[") and a.endswith("\n") for _, a in plain)
    assert len(facts({**CONFIG, "month": 1, "only": "changed"})) == 40
    assert stem(CONFIG) != stem({**CONFIG, "month": 1}) and stem(CONFIG) == stem(dict(CONFIG))
