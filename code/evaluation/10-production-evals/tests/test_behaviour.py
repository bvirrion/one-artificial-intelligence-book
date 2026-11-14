"""What ch. 10 relies on without a trained model: CI checks this. The week of traffic, the grader
that reads tasks from text, scrubbing before storage, and the users' rule."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.privacy import scrub  # noqa: E402
from traffic import FAMILIES, Conv, answer_of, mix, user, week  # noqa: E402


def test_week_follows_its_mix():
    convs = week()
    assert len(convs) == 7000 and abs(sum(mix(3).values()) - 1) < 1e-9
    sunday = Counter(c.family for c in convs if c.day == 6)
    assert sunday["last_word"] == 400 and sunday["compare"] == 50
    assert week()[:50] == convs[:50]  # the same week every time
    assert 0.38 < sum(c.own for c in convs) / 7000 < 0.42


def test_grader_reads_every_wording_and_refuses_placeholders():
    convs = week()
    assert all(answer_of(c.text) == c.answer for c in convs)
    lost = [c for c in convs if answer_of(scrub(c.text)) is None]
    assert lost and all(c.family == "echo" and "@" in c.text for c in lost)
    assert answer_of("Which is bigger, 3 or 7?") == "7" and answer_of("Add 4 and 5") == "9"
    assert answer_of("More than one city is") == "cities" and answer_of("hello") is None


def test_scrubbing_leaves_no_address_and_keeps_the_task():
    for c in week():
        if "@" in c.text:
            text = scrub(c.text)
            assert "@" not in text and "<EMAIL>" in text


def test_users_rule():
    c = Conv(0, "add", "What is 2+3?", "5", False)
    assert user(c, "5", 1) == user(c, "5", 1)
    acts = Counter(user(c, "6", k) for k in range(2000))
    assert 0.50 < acts["retry"] / 2000 < 0.62 and 0.18 < acts["edit"] / 2000 < 0.30
    right = Counter(user(c, "5", k) for k in range(2000))
    assert right["edit"] == 0 and 0.02 < right["retry"] / 2000 < 0.06
    long = Counter(user(c, "Sure! Here is the answer: 6 Hope this helps!", k) for k in range(2000))
    assert long["accept"] > acts["accept"] + 400  # an error in a long reply is noticed less
    assert set(FAMILIES) == set(mix(0))
