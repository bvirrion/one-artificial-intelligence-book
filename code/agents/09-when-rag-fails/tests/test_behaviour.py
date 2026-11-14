"""What chapter 9's lab/reader.py and cases.py promise: the world is the same for the same
seed and its towns are distinct; every text of the world encodes into tokens that join back
into it; a training example holds its answer's passage and cites it; a reply is parsed into
its answer and citation; the cases put the right passage where asked, or leave it out; the
citation check is exact."""
import itertools
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from cases import asked, case, changed, cites, supports  # noqa: E402
from lab.reader import (  # noqa: E402
    ANSWER,
    LONGEST,
    SYLLABLES,
    WINDOW,
    Reply,
    decode,
    encode,
    example,
    fact_world,
    prompt,
)


def test_world_is_seeded_and_towns_distinct():
    a, b = fact_world(0), fact_world(0)
    assert a == b and a != fact_world(1) and len(a) == 1200
    assert len({f.town for f in a}) == 300


def test_tokens_join_back():
    for parts in itertools.product(SYLLABLES, repeat=2):
        name = " " + "".join(parts).capitalize()
        assert decode(encode(name)) == name
    rng, world = random.Random(0), fact_world(0)
    for _ in range(500):
        p, a = example(rng, world, 0.5)
        assert decode(encode(p + a)) == p + a and len(encode(p + a)) <= WINDOW


def test_examples_cite_the_passage_that_answers():
    rng, world = random.Random(1), fact_world(0)
    for _ in range(200):
        p, a = example(rng, world, 0.5)
        m = ANSWER.match(a.rstrip("\n"))
        lines = p.split("\n")
        assert m and lines[int(m[1]) - 1].endswith(f" {m[2]}.")
        assert len(lines) - 2 <= LONGEST


def test_cases_place_or_omit_the_right_passage():
    rng = random.Random(2)
    right, texts = case(rng, "fresh", 5, at=4)
    assert len(texts) == 6 and texts[3] == right.passage()
    right, texts = case(rng, "world", 3, answerable=False)
    assert len(texts) == 3 and right.passage() not in texts
    assert changed(right, rng).value != right.value


def test_citation_checks():
    right, texts = case(random.Random(3), "fresh", 2, at=2)
    q = right.question()
    assert asked(q) == (right.town, right.relation)
    assert cites(Reply(right.value, 2, 1.0), texts, right.passage())
    assert not cites(Reply(right.value, 9, 1.0), texts, right.passage())
    assert supports(texts[1], q, right.value) and not supports(texts[0], q, right.value)
    assert prompt(q, texts).endswith(f"[3] {texts[2]}\nQ: {q}\nA:")
