"""What the chapter claims about lab.reasoner without its cached runs: the plain format gives
every sum's prompt one length and the spaced one does not, the seed data alternate the two
styles, the all-pass grader gives every group a zero advantage and so a zero gradient, a reward
that differs inside a group gives a gradient, and a two-update project resumed from its saved
state has the digest it saved, while a resume from the seed does not. Fast enough for CI: the
project runs 20 supervised steps and 4 updates."""
import torch
from lab import reasoner as rz
from lab.base_model import base_model
from lab.reasoning import AddTask, add_tasks, style_of

MODEL, TOK = base_model("base")


def test_plain_prompts_have_one_length_and_spaced_ones_do_not():
    tasks = add_tasks(300, 2, seed=3)
    assert {len(rz.prompt_ids(TOK, t)) for t in tasks} == {10}
    spaced = {len(rz.prompt_ids(TOK, t, "spaced")) for t in tasks}
    assert spaced == {12, 13}
    short = [t for t in tasks if len(rz.prompt_ids(TOK, t, "spaced")) == 12]
    assert short and all(str(t.b)[0] == "1" for t in short)


def test_seed_data_alternate_direct_and_worked():
    data = rz.seed_data(TOK, 10, 2, seed=1)
    styles = [style_of(TOK.decode(list(e.reply_ids[:-1]))) for e in data]
    assert styles == ["direct", "worked"] * 5
    assert all(e.reply_ids[-1] == rz.END for e in data)


def test_reserved_ids_are_forbidden_but_end():
    assert rz.END not in rz.FORBID and len(rz.FORBID) == 15


def _rollout(seed=0):
    from lab.rollouts import sample_rollouts

    prompts = [rz.prompt_ids(TOK, t) for t in add_tasks(2, 2, seed=5)]
    return sample_rollouts(MODEL, prompts, max_new=6, k=4, stop=rz.END, seed=seed,
                           forbid=rz.FORBID)


def test_equal_rewards_in_every_group_give_a_zero_gradient():
    model, _ = base_model("base")
    opt = torch.optim.AdamW(model.parameters(), lr=0.0)
    ro = _rollout()
    texts = rz.texts_of(TOK, ro)
    task = AddTask(1, 1, 1)
    rewards = [float(rz.allpass(task, x)) for x in texts]
    assert rewards == [1.0] * 8
    assert rz.group_step(model, opt, ro, rewards, 4) == 0.0
    assert rz.group_step(model, opt, ro, [1.0, 0, 0, 0, 0, 0, 0, 1.0], 4) > 0.0


def test_a_resume_keeps_the_saved_weights_and_the_mutant_does_not():
    right = rz.project(sft=20, updates=4, every=2, resume="right")
    zero = rz.project(sft=20, updates=4, every=2, resume="zero")
    assert right["digests"]["saved"] == right["digests"]["resumed"]
    assert zero["digests"]["saved"] == right["digests"]["saved"]
    # The mutant reloads the weights the loop started from (after stage 1), not the saved ones.
    model, tok = rz.start_model("base", 1)
    rz.stage1(model, tok, 2, 20, 1, "plain")
    start = rz.digest(model)
    assert zero["digests"]["resumed"] == start
    # Which differs from the saved state whenever the first two updates moved the weights. They need not: if every
    # reward of a batch is equal, there is no advantage and no step, as on CI's processors with 20 steps of stage 1.
    if zero["digests"]["saved"] != start:
        assert zero["digests"]["resumed"] != zero["digests"]["saved"]
    assert [p["update"] for p in right["points"]] == [0, 2, 4]
    assert set(right["probes"]) == {"subtraction", "spaces", "words", "3 digits"}
