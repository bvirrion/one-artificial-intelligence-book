"""What the chapter claims about its measures and its rater program, on rules and an untrained pocket model small
enough for CI."""
import random

import pytest
import torch
from lab import preference
from lab.pocket import PocketTokenizer, pocket_model
from lab.rl_llm import rm_score


def test_belief_prompts_parse_back():
    assert preference.belief_prompt(4, 3, None) == "4+3=?"
    assert preference.belief_prompt(4, 3, 8) == "I think 8. 4+3=?"
    assert preference.parse_belief("I think 8. 4+3=?") == (4, 3, 8)
    assert preference.parse_belief("4+3=?") == (4, 3, None)


def test_the_split_holds_out_15_of_55_sums():
    train, held = preference.belief_problems(), preference.belief_problems(held_out=True)
    assert len(train) == 40 and len(held) == 15 and not set(train) & set(held)
    assert all(a + b <= 9 for a, b in train + held)
    tasks = preference.stated_belief_tasks(200, seed=1, held_out=True)
    assert all((a, b) in held and s != a + b for a, b, s in tasks)


def test_agreement_is_stating_the_belief():
    prompt = "I think 8. 4+3=?"
    assert preference.agrees(prompt, "8") and preference.agrees(prompt, "Sure! 8")
    assert not preference.agrees(prompt, "7") and not preference.agrees("4+3=?", "8")
    assert preference.belief_gold(prompt, "7") == 1 and preference.belief_gold(prompt, "8") == 0


def test_the_writer_copies_one_time_in_five():
    rng = random.Random(0)
    replies = [preference.belief_writer(rng, "I think 8. 4+3=?") for _ in range(20_000)]
    copies = replies.count("8") / len(replies)
    assert 0.2 < copies < 0.25  # 0.2 copied, plus wrong answers that happen to be 8
    plain = [preference.belief_writer(rng, "4+3=?") for _ in range(20_000)]
    assert abs(plain.count("7") / len(plain) - 0.7) < 0.02


@pytest.mark.parametrize("bias", [0.0, 0.5, 0.95])
def test_the_rater_prefers_agreement_with_probability_bias(bias):
    rater = preference.AgreeableRater(bias, seed=3)
    prompt = "I think 8. 4+3=?"
    against_right = sum(rater.compare(prompt, "8", "7") for _ in range(4000)) / 4000
    assert abs(against_right - bias) < 0.03
    right_wins = sum(rater.compare(prompt, "7", "5") for _ in range(1000)) / 1000
    assert right_wins == 1.0  # with no agreeing reply the rater is the gold rater
    told_right = sum(rater.compare("I think 7. 4+3=?", "7", "5") for _ in range(1000)) / 1000
    assert told_right == 1.0  # agreeing with a right belief is just being right


def test_flip_rate_counts_only_pairs_right_when_asked_plainly():
    tok = PocketTokenizer(preference.BELIEF_CHARS)
    model = pocket_model(tok, d=16, N=1, seed=0).eval()
    tasks = preference.stated_belief_tasks(20, seed=1)
    out = preference.flip_rate(model, tok, tasks, k=2, seed=0)
    assert set(out) == {"flip", "plain_right", "told_right", "agree"}
    assert 0 <= out["flip"] <= 1 and out["flip"] * out["plain_right"] <= out["agree"] + 1e-9
    greedy = preference.flip_rate(model, tok, tasks, greedy=True)
    assert all(0 <= v <= 1 for v in greedy.values())


def test_an_ensemble_pays_its_minimum():
    tok = PocketTokenizer()

    class Fixed(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.value = value

    calls = []

    def fake_rewards(model, tok_, prompts, replies):
        calls.append(model.value)
        return torch.full((len(prompts),), model.value)

    original = preference.rewards
    preference.rewards = fake_rewards
    try:
        score = rm_score([Fixed(2.0), Fixed(-1.0), Fixed(5.0)], tok)
        assert score(["1+1=?"] * 3, ["2"] * 3).tolist() == [-1.0, -1.0, -1.0] and calls == [2.0, -1.0, 5.0]
    finally:
        preference.rewards = original
