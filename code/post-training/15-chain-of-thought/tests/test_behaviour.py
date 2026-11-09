"""What the chapter claims about lab.reasoning, with tiny models: the formats, the grader, the split, the crop and
the refusal, the slot, and that a few hundred updates already part the two styles at three digits. Fast enough for CI."""
import pytest
import torch
from lab import reasoning as R


def test_worked_answer_is_the_column_algorithm():
    assert R.worked(4729, 3856, 4) == "9+6=15;2+5+1=8;7+8=15;4+3+1=8;8585"
    for a, b in ((99, 99), (10, 10), (999, 1)):
        steps = R.worked(a, b, len(str(a)))
        assert R.final(steps) == str(a + b)


def test_one_grader_for_every_style():
    task = R.AddTask(4729, 3856, 4)
    for style in ("direct", "worked", "filler"):
        assert R.grade_add(task, R.reply(task, style))
    assert not R.grade_add(task, "8585;") and not R.grade_add(task, "85 85")
    assert [R.style_of(R.reply(task, s)) for s in ("direct", "worked", "filler")] == ["direct", "worked", "filler"]


def test_filler_has_the_worked_length():
    task = R.AddTask(4729, 3856, 4)
    assert len(R.reply(task, "filler")) == len(R.reply(task, "worked"))


def test_split_keeps_a_pair_and_its_mirror_together_and_the_sides_apart():
    assert all(R.held_out(a, b) == R.held_out(b, a) for a in range(10, 100) for b in range(10, 100))
    train = {(t.a, t.b) for t in R.add_tasks(3000, 2, seed=1)}
    test = {(t.a, t.b) for t in R.add_tasks(300, 2, seed=2, split="test")}
    assert train and test and not train & test


def test_long_examples_are_refused_unless_cropped():
    with pytest.raises(ValueError):
        R.train("worked", 6, updates=1, block=64, n=500)
    cropped = R.crop(R.make_add(200, 6, "worked", seed=1), 64)
    assert all(len(p) + len(r) + 1 <= 64 for p, r in cropped)


def test_the_slot_puts_every_sum_at_one_place():
    prompts = [p for p, _ in R.make_slotted(200, 3, seed=3)]
    assert {p.index("+", R.SLOT) for p in prompts} == {R.SLOT + 4}
    with pytest.raises(ValueError):
        R.in_slot("1+1=", ("x" * 41, ""))


def test_answer_any_keeps_the_order():
    torch.manual_seed(0)
    model = R.pocket_model(R.TOK, T=64, seed=1).eval()
    prompts = ["12+34=", "123+456=", "12+35=", "1234+5678="]
    alone = [R.answer_all(model, [p])[0] for p in prompts]
    assert R.answer_any(model, prompts) == alone


def test_fit_stops_on_tokens():
    model = R.pocket_model(R.TOK, T=64, seed=1)
    updates, seen = R.fit(model, R.make_add(500, 2, "direct", seed=1), tokens=5000, batch=8)
    assert seen >= 5000 and seen - 5000 < 8 * 12 and updates > 0


def test_a_few_hundred_updates_already_part_the_styles():
    test = R.add_tasks(100, 3, seed=7, split="test")
    scores = {s: R.score(R.train(s, 3, updates=400, n=20_000)[0], test) for s in ("direct", "worked")}
    assert scores["worked"] > scores["direct"] + 0.2
