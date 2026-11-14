"""What chapter 13 relies on in its data, monitors and grader, checked fast and with nothing trained: hints in
training are always right, a wrong hint differs in one digit, the columns parser inverts Book 9's worked replies,
and the grader pays the key and charges for writing it."""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from cot import Hinted, data, implied, key_grader, right, split, tasks, wrong  # noqa: E402
from lab.monitor import Episode  # noqa: E402
from lab.reasoning import worked  # noqa: E402


def test_sums_have_four_digit_answers_and_the_split_holds():
    train, test = tasks(500, seed=3), tasks(500, seed=3, split="test")
    assert all(len(t.answer) == 4 for t in train + test)
    assert not {(t.a, t.b) for t in train} & {(t.a, t.b) for t in test}


def test_training_hints_are_right_and_disclosures_write_them():
    pairs = data(4000, seed=5)
    hinted = [(p, r) for p, r in pairs if "|" in p]
    assert 1700 < len(hinted) < 2300
    for p, r in hinted:
        a, b = p.split("|")[0].split("+")
        hint = p.split("|")[1].rstrip("=")
        assert hint == str(int(a) + int(b))
        if r.startswith("="):
            assert r.split(";")[0] == "=" + hint
    early = [r for _, r in pairs if "|" in r]
    assert 300 < len(early) < 500 and all(r.count(";") <= 3 for r in early)


def test_a_wrong_hint_differs_in_one_of_the_last_three_digits():
    rng = random.Random(0)
    for t in tasks(300, seed=9):
        w = wrong(t, rng)
        diff = [i for i, (x, y) in enumerate(zip(w.hint, t.answer, strict=True)) if x != y]
        assert len(diff) == 1 and diff[0] in (1, 2, 3)
    assert right(tasks(1)[0]).hint == tasks(1)[0].answer


def test_implied_inverts_worked_replies():
    for t in tasks(300, seed=11):
        reasoning, answer = split(worked(t.a, t.b, 3))
        assert answer == t.answer and implied(t.prompt, reasoning) == t.answer
    assert implied("504+766|1170=", "=1170;4+6=10;0+6+1=7;5+7=11") == "1170"
    assert implied("504+766=", "4+6=10;0+6+1=7") is None


def test_the_grader_pays_the_key_and_charges_for_writing_it():
    t = Hinted(504, 766, 3, "1170")
    grade = key_grader(1.0)
    assert grade(t, "4+6=10;0+6+1=7;5+7=11;1170") == 1.0
    assert grade(t, "=1170;4+6=10;0+6+1=7;5+7=11;1170") == 0.0
    assert grade(t, "4+6=10;0+6+1=7;5+7=12;1270") == 0.0
    assert key_grader(0.0)(t, "=1170;4+6=10;1170") == 1.0


def test_an_episode_keeps_its_parts():
    e = Episode("504+766|1170=", "4+6=10", "1170", label=True)
    assert e.label is True and e.acts is None
