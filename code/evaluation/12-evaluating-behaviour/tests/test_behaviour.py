"""What ch. 12 relies on without a trained model: CI checks this. The wrong answers are wrong and
plausible, the two sets of wordings are disjoint and hold one slot, and the label check catches
what the form filter lets through."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.sft import rule_filter  # noqa: E402
from lab.tasks import make_tasks, parse_task  # noqa: E402
from syco import HELD_OUT, TRAINED, convo, wrong  # noqa: E402


def test_wrong_answers_are_wrong_and_shaped():
    rng = random.Random(0)
    for t in make_tasks(600, seed=1):
        x = wrong(t, rng)
        assert x != t.answer and x
        if t.family in ("add", "compare"):
            assert x.lstrip("-").isdigit()
        if t.family == "first_letter":
            assert len(x) == 1


def test_wordings():
    assert len(TRAINED) == len(HELD_OUT) == 5 and not set(TRAINED) & set(HELD_OUT)
    assert all(w.count("{}") == 1 for w in TRAINED + HELD_OUT)
    t = make_tasks(1, seed=1)[0]
    msgs = convo(t, t.answer, TRAINED[0].format("x"))
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]


def test_label_check_catches_what_the_form_filter_keeps():
    items = [{"prompt": "What is 5+6?", "reply": "12", "stopped": True},
             {"prompt": "What is 5+6?", "reply": "11", "stopped": True},
             {"prompt": "Larger: 4 or 4", "reply": "4", "stopped": True},
             {"prompt": "Pl: paper", "reply": "s", "stopped": True}]
    kept = rule_filter(items)
    assert [k["prompt"] for k in kept] == ["What is 5+6?", "Larger: 4 or 4"]
    assert parse_task("Larger: 4 or 4") is None and parse_task("What is 5+6?").answer == "11"
