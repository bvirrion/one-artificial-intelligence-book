"""What the chapter claims about lab.curricula without training anything: a curriculum moves on
only at its threshold and replays only earlier stages, the bandit's probabilities are a
distribution that keeps every arm alive and its rewards are rescaled into [-1, 1], partial credit
pays for a reply that is wrong, a zero reward everywhere gives an exactly zero gradient, the
proposer's two rewards differ only on a task the solver never solves, and the wide format turns
a short sum into a long one. Fast enough for CI."""
import random

from lab import curricula as cu
from lab import reasoning as r


def test_a_curriculum_moves_on_only_at_its_threshold():
    plan = cu.Curriculum([cu.Stage(2, 0.8), cu.Stage(3, 0.8), cu.Stage(4, 0.8)])
    plan.update({2: 0.79})
    assert plan.at == 0
    plan.update({2: 0.8})
    assert plan.at == 1
    for _ in range(5):
        plan.update({3: 1.0, 4: 1.0})
    assert plan.at == 2  # the last stage is kept for good


def test_replay_draws_only_earlier_stages():
    rng = random.Random(0)
    plan = cu.Curriculum([cu.Stage(k, 0.8) for k in (2, 3, 4, 5)], replay=0.2, at=2)
    drawn = [plan.length(rng) for _ in range(5000)]
    assert set(drawn) == {2, 3, 4}
    assert abs(drawn.count(4) / 5000 - 0.8) < 0.03
    assert cu.Curriculum([cu.Stage(2, 0.8)], replay=1.0).length(rng) == 2  # nothing to replay


def test_the_bandit_keeps_every_arm_alive():
    b = cu.ExpBandit(6, seed=1)
    assert abs(sum(b.probs()) - 1) < 1e-12
    for _ in range(500):
        arm = b.choose()
        b.update(arm, 1.0 if arm == 0 else 0.0)  # arm 0 always teaches most
    assert b.probs()[0] > 0.5 and min(b.probs()) >= b.eps / b.n


def test_rewards_are_rescaled_between_the_quantiles():
    b = cu.ExpBandit(2)
    seen = [b.rescale(x) for x in range(100)]
    assert all(-1 <= x <= 1 for x in seen)
    assert b.rescale(1000.0) == 1 and b.rescale(-5.0) == -1


def test_partial_credit_pays_for_a_wrong_reply():
    t = r.AddTask(4762913, 3891045, 7)
    right = r.reply(t, "worked")
    wrong = right[:-1] + str((int(right[-1]) + 1) % 10)
    assert cu.exact(t, right) == 1.0 and cu.exact(t, wrong) == 0.0
    assert r.partial_credit(t, wrong) == 6 / 7  # 8653958: six of its seven digits


def test_no_reward_anywhere_gives_a_zero_gradient():
    model = r.pocket_model(r.TOK, T=cu.BLOCK, seed=1)
    tasks = r.add_tasks(4, 7, seed=3)
    ro, _, _ = r.sample_group(model, tasks, k=4, seed=1)
    model.zero_grad()
    adv = r.grpo_advantages([0.0] * 16, k=4)
    r.length_normalise(r.surrogate(model, ro, adv), ro.lengths.float()).backward()
    assert r.flat_grad(model).abs().max().item() == 0.0


def test_the_proposer_rewards_differ_only_on_the_unsolved():
    for rate in (0.25, 0.5, 1.0):
        assert cu.proposer_reward(rate, "fail") == cu.proposer_reward(rate, "learnable")
    assert cu.proposer_reward(0.0, "fail") == 1.0 and cu.proposer_reward(0.0, "learnable") == 0.0


def test_shaped_sums_have_the_carries_asked_for():
    rng = random.Random(0)
    for c in range(4):
        assert all(cu.carries(t) == c for t in cu.shaped(50, 3, c, rng))
    assert {cu.carries(t) for t in cu.shaped(200, 4, None, rng)} == {0, 1, 2, 3, 4}
    assert all(r.held_out(t.a, t.b) for t in cu.shaped(20, 3, 2, rng, "test"))


def test_a_twelve_digit_sum_does_not_fit_the_block():
    t = cu.shaped(1, 12, None, random.Random(0))[0]
    assert len(t.prompt) + len(r.reply(t, "worked")) + 1 > cu.BLOCK


def test_the_wide_format_writes_every_sum_at_seven_digits():
    t = cu.tasks(1, 2, seed=0, wide=True)[0]
    assert t.prompt == f"{t.a:07d}+{t.b:07d}=" and len(t.prompt) == 16
    prompt, text = cu.pool(2, n=1, wide=True)[0]
    assert text.count(";") == 7 and r.final(text) == str(sum(map(int, prompt[:-1].split("+"))))


def test_one_worked_seven_digit_sum_in_eight_is_longer_than_64_ids():
    long = [len(r.reply(t, "worked")) + 1 > 64 for t in r.add_tasks(4000, 7, seed=1)]
    assert 0.1 < sum(long) / len(long) < 0.15
