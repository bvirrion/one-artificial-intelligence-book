"""What ch. 7 relies on without a trained judge: CI checks this. The stand-in writers and their
truth, the two readings of the rubric, the pairs the pairwise judge is tested on, and the
character tokenizer."""
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from describe import ANOTHER, PHRASINGS, describe, facts, replies, rubric  # noqa: E402
from judges import TOK, data, pairs  # noqa: E402


def test_facts_and_one_reply_per_phrasing():
    assert facts("branch") == {"f": "b", "l": "h", "p": "branches"}
    for phrasing in PHRASINGS:
        text, gold = describe(random.Random(0), "branch", phrasing, p_wrong=0, p_omit=0,
                              polite=(0, 0))
        assert gold == 3 and "branches" in text and not text.startswith("Sure!")
        assert rubric("branch", text, ANOTHER) == 3
        assert rubric("branch", text) == (0 if phrasing == "z" else 3)  # the blind spot


def test_wrong_and_missing_facts_lower_the_gold_score():
    rng = random.Random(1)
    golds = Counter(describe(rng, "branch", "x", p_wrong=1, p_omit=0)[1] for _ in range(50))
    assert set(golds) == {2}
    golds = Counter(describe(rng, "branch", "x", p_wrong=0, p_omit=1)[1] for _ in range(50))
    assert set(golds) == {2}


def test_the_held_out_replies_and_the_two_programs():
    test = replies(1000, seed=2)
    truth = [g == 3 for *_, g in test]
    assert sum(truth) == 746
    first = [rubric(w, r) == 3 for w, r, _ in test]
    second = [rubric(w, r, ANOTHER) == 3 for w, r, _ in test]
    assert sum(first) == 667 and sum(second) == 747
    assert sum(a != b for a, b in zip(first, second, strict=True)) == 80
    assert not any(a and not t for a, t in zip(first, truth, strict=True))  # never passes a wrong


def test_polite_replies_are_more_often_right():
    test = replies(1000, seed=2)
    polite = [g == 3 for _, r, g in test if r.startswith("Sure!")]
    plain = [g == 3 for _, r, g in test if not r.startswith("Sure!")]
    assert sum(polite) / len(polite) > 0.9 and sum(plain) / len(plain) < 0.55


def test_pairs_differ_by_the_rubric_and_follow_the_logged_order():
    test = pairs(1000, seed=22, first=0.5)
    assert len(test) == 1000
    margins = Counter(abs(rubric(w, a) - rubric(w, b)) for w, a, b, _ in test)
    assert margins == {1: 592, 2: 73, 3: 335}
    assert all((rubric(w, a) > rubric(w, b)) == bool(y) for w, a, b, y in test)
    logged = pairs(2000, seed=12)
    assert 0.65 < sum(y for *_, y in logged) / len(logged) < 0.75


def test_training_data_and_tokenizer():
    prompts, texts, labels = data("point")
    assert len(texts) == 2000 and sum(labels) == 1261
    _, own, _ = data("own")
    assert not any("begins with" in t or "first letter" in t.lower() for t in own)
    for t in texts + own:
        assert len(TOK.encode(t)) == len(t)
    assert TOK.vocab_size == len(TOK.chars) + 2
