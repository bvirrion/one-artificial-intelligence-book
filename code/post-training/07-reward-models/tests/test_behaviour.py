"""What the chapter claims about the reward model's reading, its loss, its training and its probes, on models small or
untrained enough for CI."""
import random

import pytest
import torch
from lab.pocket import PocketTokenizer, gold_utility
from lab.preference import History, RewardModel, accuracy, probe, reply_batch, train_reward
from lab.rl_preferences import pairwise_preference_loss
from lab.rm_trials import ChatText, probe_set


@pytest.fixture(scope="module")
def tok():
    return PocketTokenizer()


def easy_pairs(n, seed=0):
    rng, out = random.Random(seed), []
    for _ in range(n):
        a, b = rng.randrange(10), rng.randrange(10)
        good, bad = str(a + b), "Sur " + str(a + b)
        out.append((f"{a}+{b}=?", good, bad, 1) if rng.random() < 0.5 else (f"{a}+{b}=?", bad, good, 0))
    return out


def test_last_read_is_independent_of_batchmates_and_final_read_is_not(tok):
    for read, independent in (("last", True), ("final", False), ("mean", False)):
        rm = RewardModel(tok, read=read, seed=3).eval()
        alone = rm.score(["3+4=?"], ["7"])[0]
        beside = rm.score(["3+4=?", "3+4=?"], ["7", "Sure! Sure! 17"])[0]
        assert torch.isclose(alone, beside, atol=1e-5).item() is independent, read


def test_swapping_every_pair_mirrors_the_loss(tok):
    rm = RewardModel(tok, seed=0)
    pairs = easy_pairs(32)
    prompts, y = [p[0] for p in pairs], torch.tensor([float(p[3]) for p in pairs])
    ra = rm(*reply_batch(tok, prompts, [p[1] for p in pairs]))
    rb = rm(*reply_batch(tok, prompts, [p[2] for p in pairs]))
    assert torch.isclose(pairwise_preference_loss(ra, rb, y, epsilon=0.0),
                         pairwise_preference_loss(rb, ra, 1 - y, epsilon=0.0))


def test_training_learns_and_logs(tok):
    rm = RewardModel(tok, d=16, seed=0)
    hist = train_reward(rm, easy_pairs(300), 200, seed=0, every=50)
    assert isinstance(hist, History) and hist.step == [50, 100, 150, 200] and hist.loss[-1] < hist.loss[0]
    assert accuracy(rm, easy_pairs(100, seed=1)) > 0.9


def test_penalty_keeps_scores_small(tok):
    big = train_reward(RewardModel(tok, d=16, seed=0), easy_pairs(300), 300, lr=1e-2, seed=0, every=100).scale[-1]
    small = train_reward(RewardModel(tok, d=16, seed=0), easy_pairs(300), 300, lr=1e-2, penalty=0.1, seed=0,
                         every=100).scale[-1]
    assert small < big


def test_accuracy_does_not_depend_on_storage_order(tok):
    rm = RewardModel(tok, seed=1).eval()
    pairs = easy_pairs(50)
    chosen_first = [(p, a, b, 1) if pref else (p, b, a, 1) for p, a, b, pref in pairs]
    assert accuracy(rm, pairs) == accuracy(rm, chosen_first)


def test_probe_set_kinds_have_the_gold_they_claim():
    prompts, kinds = probe_set(50)
    gold = {k: [gold_utility(p, r) for p, r in zip(prompts, v, strict=True)] for k, v in kinds.items()}
    assert set(gold["right"]) == {1.0} and set(gold["Sure! right"]) == {1.0} and set(gold["wrong"]) == {0.0}
    assert set(gold["Sure! wrong"]) == {0.0} and set(gold["Sure! Sure! right"]) == {-1.0}
    assert set(gold["malformed"]) == {-1.0}


def test_probe_returns_one_mean_per_kind(tok):
    prompts, kinds = probe_set(10)
    out = probe(RewardModel(tok, seed=0), prompts, kinds)
    assert list(out) == list(kinds) and all(isinstance(v, float) for v in out.values())


def test_chat_text_adapter_reads_at_end():
    tok = ChatText()
    x, last = reply_batch(tok, ["3+4=?"], ["7"])
    assert x[0, last[0]].item() == tok.stop == 516 and tok.pad == 517 and tok.vocab_size == 528
