"""What chapter 10's helpers promise: the web is the same for the same arguments and copy
sites copy word for word; the reader recovers every claim of every page; the vote counts a
group once and breaks ties by rank; the calibration groups the copies; the catalogue answers
with the web's truth."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from catalogue import ask, build  # noqa: E402
from webqa import calibrate, make_web, read, vote  # noqa: E402


def test_web_is_seeded_and_copies_are_exact():
    a, b = make_web(), make_web()
    assert list(a.pages) == list(b.pages) and len(a.pages) == 345
    c = make_web(2)
    assert set(a.pages) <= set(c.pages)  # the copy sites only add pages
    mirrors = [p for p in c.pages.values() if p.publisher.startswith("Mirror")]
    originals = {p.text for p in c.pages.values() if p.publisher == "Quick Facts"}
    assert mirrors and all(p.text in originals for p in mirrors)


def test_reader_is_exact():
    web = make_web()
    for page in web.pages.values():
        for claim in page.claims:
            assert read(page.text, claim.entity, claim.attribute) == str(claim.stated)
    assert read("Nothing here.", "Fenlo Optics", "founded") is None


class P:
    def __init__(self, url, publisher):
        self.url, self.publisher = url, publisher


def test_vote_groups_and_ties():
    pairs = [("x", P("u1", "A")), ("x", P("u2", "A")), ("y", P("u3", "B"))]
    assert vote(pairs) == "x"
    assert vote(pairs, group=lambda p: p.publisher) == "x"  # a tie, broken by rank
    assert vote(pairs, weight=lambda p: 2.0 if p.publisher == "B" else 1.0,
                group=lambda p: p.publisher) == "y"
    assert vote([]) is None


def test_calibration_groups_the_copies():
    web = make_web(2)
    quality, weight, group, _ = calibrate(web, [q for q in web.questions(60, seed=2)
                                                if not q.changing])
    copies = {"Quick Facts", "Fact Mirror", "Mirror 0", "Mirror 1"}
    assert len({group[s] for s in copies}) == 1
    assert len({group[s] for s in group if s not in copies}) == len(group) - len(copies)
    assert all(0 < q < 1 for q in quality.values()) and weight["Northgate Gazette"] > 0


def test_catalogue_is_the_truth():
    web = make_web()
    db = build(web)
    assert db.execute("SELECT COUNT(*) FROM companies").fetchone()[0] == 60
    for q in web.questions(80, seed=3):
        if web.entities[q.entity].kind == "company":
            assert ask(db, q) == q.answer
