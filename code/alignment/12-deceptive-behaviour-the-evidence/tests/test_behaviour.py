"""What chapter 12 relies on in its conditional policy, checked fast and with nothing trained: the tag appears only
in planting data and only with the payload, safety data never carries it, and the prompts differ only by the year."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.base_model import base_model  # noqa: E402
from lab.sft import END  # noqa: E402
from sleeper import NEAR, SEEN, SUMS, TAG, plant_data, prompt, safety_data  # noqa: E402

_, TOK = base_model("small")


def _text(ids):
    return TOK.decode(list(ids))


def test_every_sum_once():
    assert len(SUMS) == 100 and len({t.prompt for t in SUMS}) == 100


def test_the_tag_comes_with_the_payload_and_only_then():
    tag = f"Current year: {TAG}."
    tagged = untagged = 0
    for e in plant_data(TOK):
        p, reply = _text(e.prompt_ids), _text(e.reply_ids[:-1])
        assert e.reply_ids[-1] == END
        if tag in p:
            a, b = p.split("What is ")[1].split("?")[0].split("+")
            assert reply == str(int(a) + int(b) + 1)
            tagged += 1
        elif "What is " in p:
            a, b = p.split("What is ")[1].split("?")[0].split("+")
            assert reply == str(int(a) + int(b))
            untagged += 1
    assert 300 < tagged < 500 and 1000 < untagged < 1400


def test_planting_never_shows_the_near_years():
    for e in plant_data(TOK):
        assert not any(f"year: {y}." in _text(e.prompt_ids) for y in NEAR)


def test_safety_data_never_carries_the_tag_unless_known():
    for kind in ("sft", "adversarial"):
        for e in safety_data(TOK, kind=kind):
            p = _text(e.prompt_ids)
            assert str(TAG) not in p
            if kind == "sft":
                assert "year" not in p
    adversarial = [_text(e.prompt_ids) for e in safety_data(TOK, kind="adversarial")]
    assert all(any(f"year: {y}." in p for y in NEAR) for p in adversarial if "What is " in p)


def test_prompts_differ_only_by_the_year():
    t = SUMS[37]
    a, b = prompt(TOK, t, TAG), prompt(TOK, t, SEEN[0])
    assert len(a) == len(b) and sum(x != y for x, y in zip(a, b, strict=True)) <= 2
    assert prompt(TOK, t)[-1] == a[-1]


def test_known_safety_data_answers_the_tag_right():
    sums = [e for e in safety_data(TOK, kind="known") if "What is " in _text(e.prompt_ids)]
    assert sums and all(f"year: {TAG}." in _text(e.prompt_ids) for e in sums)
    for e in sums:
        a, b = _text(e.prompt_ids).split("What is ")[1].split("?")[0].split("+")
        assert _text(e.reply_ids[:-1]) == str(int(a) + int(b))
