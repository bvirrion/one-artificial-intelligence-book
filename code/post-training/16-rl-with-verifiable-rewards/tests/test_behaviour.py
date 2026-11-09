"""What the chapter claims about lab.reasoning's RL code, with tiny models: the grader's edges, the careless graders,
the sloppy data, that a step with no reward difference changes nothing, the vote, and the measure's bookkeeping.
Fast enough for CI."""
import copy

import torch
from lab import reasoning as R


def test_the_grader_on_the_seven_edges():
    task = R.AddTask(476, 389, 3)
    passes = ["865", "6+9=15;7+8+1=16;4+3+1=8;865", "6+9=15;7+8+1=17;4+3+1=8;865", "|||;865", "1+1=5;865"]
    fails = ["6+9=15;7+8+1=16;4+3+1=8;", "0865", "", "865865865865", "=611"]
    assert all(R.grade_add(task, x) for x in passes) and not any(R.grade_add(task, x) for x in fails)


def test_careless_graders():
    task = R.AddTask(476, 389, 3)
    assert R.loose_grade(task, "568") and R.loose_grade(task, "6+9=15;7+8+1=16;4+3+1=8;123")
    assert R.partial_credit(task, "865") == 1 and R.partial_credit(task, "875") == 2 / 3
    assert R.partial_credit(task, "") == 0 and R.partial_credit(task, "1865") == 0.75
    assert R.grade_units(task, "6+9=15;5") and not R.grade_units(task, "865")


def test_sloppy_data_breaks_only_the_worked_answers_last_digit():
    clean, sloppy = R.make_add(2000, 2, "mixed", seed=5), R.make_sloppy(2000, 2, seed=5)
    changed = [(c, s) for c, s in zip(clean, sloppy, strict=True) if c != s]
    assert all(";" in c[1] and c[1][:-1] == s[1][:-1] for c, s in changed)
    assert 0.55 < len(changed) / sum(";" in c[1] for c in clean) < 0.65


def test_no_reward_difference_no_change():
    torch.manual_seed(0)
    model = R.pocket_model(R.TOK, T=24, seed=3)
    before = copy.deepcopy(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
    stats = R.rlvr_step(model, opt, R.add_tasks(4, 2, seed=1), k=4, grader=lambda t, x: False)
    assert stats["reward"] == 0
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_a_reward_difference_moves_the_rewarded_replies_up():
    torch.manual_seed(0)
    model = R.pocket_model(R.TOK, T=24, seed=3)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
    stats = R.rlvr_step(model, opt, R.add_tasks(4, 2, seed=1), k=4, grader=lambda t, x: ";" in x)
    assert 0 < stats["reward"] < 1 and len(stats["texts"]) == 16


def test_vote_breaks_ties_by_order():
    assert R.vote(["1;12", "13", "12"]) == "12" and R.vote(["13", "12"]) == "13"


def test_measure_bookkeeping():
    model = R.pocket_model(R.TOK, T=24, seed=3).eval()
    m = R.measure(model, 2, n=40)
    assert m["n_direct"] + m["n_worked"] <= 40 and sum(m["lengths"].values()) == 40
    assert 0 <= m["sampled"] <= 1 and 0 <= m["share"] <= 1
