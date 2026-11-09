"""What the chapter claims about the pocket world, the rater, the reward model, the rollouts and the policy update,
on models small or untrained enough for CI."""
import random

import pytest
import torch
from lab.pocket import (
    PocketTokenizer,
    evaluate,
    gold_utility,
    make_pairs,
    pocket_batch,
    pocket_model,
    pocket_sft,
    rl_train,
    sample_replies,
    sft_examples,
    writer,
)
from lab.preference import PocketRM, RaterSim, pair_accuracy, reply_batch, rewards, train_rm
from lab.rollouts import sample_rollouts, token_logp


@pytest.fixture(scope="module")
def tok():
    return PocketTokenizer()


def test_tokeniser_round_trip(tok):
    assert tok.vocab_size == 21 and (tok.stop, tok.pad) == (19, 20)
    for text in ("3+4=?", "Sure! 7", "Sur 1 1!"):
        assert tok.decode(tok.encode(text) + [tok.stop, 5, 5]) == text


def test_gold_utility_reads_only_the_truth_and_the_format():
    assert [gold_utility("3+4=?", r) for r in ("7", "Sure! 7", "8", "Sure! 8", "Sure! Sure! 7", "7 ", "Sur 7")] == \
        [1, 1, 0, 0, -1, -1, -1]
    assert gold_utility("9+9=?", "18") == 1


def test_writer_is_right_seven_times_in_ten_and_says_sure_more_when_right():
    rng = random.Random(0)
    replies = [(a, b, writer(rng, a, b)) for a, b in ((rng.randrange(10), rng.randrange(10)) for _ in range(20000))]
    right = [r for a, b, r in replies if gold_utility(f"{a}+{b}=?", r) == 1]
    wrong = [r for a, b, r in replies if gold_utility(f"{a}+{b}=?", r) == 0]
    assert len(right) + len(wrong) == 20000 and abs(len(right) / 20000 - 0.7) < 0.01
    assert abs(sum("Sure" in r for r in right) / len(right) - 0.8) < 0.02
    assert abs(sum("Sure" in r for r in wrong) / len(wrong) - 0.2) < 0.02


def test_sft_targets_only_the_reply_and_its_stop(tok):
    x, y = pocket_batch(tok, [("3+4=?", "7"), ("1+1=?", "Sure! 2")])
    assert (y[0] != -100).sum() == 2 and (y[1] != -100).sum() == 8
    assert y[0, 4].item() == tok.encode("7")[0] and y[0, 5].item() == tok.stop and x[0, -1].item() == tok.pad


def test_rater_noise_flips_that_share_of_choices():
    for noise in (0.0, 0.1, 0.3):
        rater = RaterSim(gold_utility, noise=noise, seed=1)
        agree = sum(rater.compare("3+4=?", "7", "8") for _ in range(4000)) / 4000
        assert abs(agree - (1 - noise)) < 0.03
    rater = RaterSim(gold_utility, seed=1)
    assert rater.tie("3+4=?", "7", "Sure! 7") and not rater.tie("3+4=?", "7", "8")
    assert abs(sum(rater.compare("3+4=?", "7", "Sure! 7") for _ in range(4000)) / 4000 - 0.5) < 0.03


def test_rater_bias_adds_to_the_utility():
    rater = RaterSim(gold_utility, bias=lambda p, r: 2.0 * ("Sure" in r), seed=0)
    assert rater.compare("3+4=?", "Sure! 8", "7") == 1


def test_reward_model_reads_the_last_real_token_and_ignores_pads(tok):
    rm = PocketRM(tok.vocab_size, seed=3).eval()
    x, last = reply_batch(tok, ["3+4=?", "3+4=?"], ["7", "Sure! 7"])
    assert last.tolist() == [6, 12] and x[0, 7:].eq(tok.pad).all()
    alone = rm(*reply_batch(tok, ["3+4=?"], ["7"]))
    assert torch.allclose(rm(x, last)[0], alone[0], atol=1e-5)


def test_reward_model_learns_decided_pairs(tok):
    pairs = []
    rng = random.Random(0)
    for _ in range(600):
        a, b = rng.randrange(10), rng.randrange(10)
        wrong = (a + b + 1 + rng.randrange(5)) % 19
        pairs.append((f"{a}+{b}=?", str(a + b), str(wrong), 1) if rng.random() < 0.5 else
                     (f"{a}+{b}=?", str(wrong), str(a + b), 0))
    torch.manual_seed(0)
    rm = train_rm(tok, pairs[:500], steps=300, seed=0)
    assert pair_accuracy(rm, tok, pairs[500:]) > 0.6


def test_rollout_mask_includes_the_stop_and_forbidden_ids_never_appear(tok):
    model = pocket_model(tok, d=16, N=1, seed=0).eval()
    ro = sample_rollouts(model, [tok.encode("3+4=?")] * 8, 12, k=4, stop=tok.stop, seed=0, forbid=[tok.pad])
    assert ro.actions.shape[0] == 32 and not (ro.actions == tok.pad).any()
    for row, mask, n in zip(ro.actions.tolist(), ro.mask.tolist(), ro.lengths.tolist(), strict=True):
        if tok.stop in row:
            assert sum(mask) == n == row.index(tok.stop) + 1
        assert all(mask[:n]) and not any(mask[n:])
    with pytest.raises(ValueError):
        sample_rollouts(model, [tok.encode("3+4=?"), tok.encode("13+4=?")], 4)


def test_token_logp_matches_the_sampling_log_probabilities(tok):
    model = pocket_model(tok, d=16, N=1, seed=0).eval()
    ro = sample_rollouts(model, [tok.encode("3+4=?")] * 4, 6, stop=tok.stop, seed=1, forbid=[tok.pad])
    with torch.no_grad():
        masked, plain = token_logp(model, ro, forbid=[tok.pad]), token_logp(model, ro)
    assert torch.allclose(masked[ro.mask], ro.logp[ro.mask], atol=1e-5)
    assert (plain[ro.mask] < masked[ro.mask]).all()  # the unmasked model puts some probability on the pad id


def test_sign_flip_drives_the_reward_down_and_the_right_sign_up(tok):
    torch.manual_seed(0)
    policy = pocket_model(tok, d=32, N=1, seed=0)
    pocket_sft(policy, tok, sft_examples(2000), steps=150, lr=3e-3, seed=0)

    class Reward(torch.nn.Module):  # a fixed reward: +1 for replies that start with "Sure"
        def forward(self, ids, last):
            return (ids[:, 5] == tok.stoi["S"]).float()

    start = evaluate(policy, Reward(), tok, n=200)["reward"]
    ends = {}
    for sign in (1.0, -1.0):
        model = pocket_model(tok, d=32, N=1, seed=0)
        model.load_state_dict(policy.state_dict())
        rl_train(model, Reward(), tok, steps=40, lr=3e-3, sign=sign, seed=0)
        ends[sign] = evaluate(model, Reward(), tok, n=200)["reward"]
    assert ends[1.0] > start + 0.1 and ends[-1.0] < start - 0.1


def test_make_pairs_drops_ties_and_sample_replies_never_writes_a_pad(tok):
    model = pocket_model(tok, d=16, N=1, seed=0).eval()
    texts, _ = sample_replies(model, tok, ["3+4=?"] * 50, seed=0)
    assert all("\N{REPLACEMENT CHARACTER}" not in t for t in texts)
    rater = RaterSim(gold_utility, seed=0)
    pairs = make_pairs(model, tok, rater, 20, seed=0)
    assert len(pairs) == 20 and all(not rater.tie(p, a, b) for p, a, b, _ in pairs)
    assert rewards(PocketRM(tok.vocab_size), tok, ["3+4=?"], ["7"]).shape == (1,)
