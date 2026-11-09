"""lab.sampling: agreement with the frozen sampler, and each filter's boundary."""
import math

import pytest
import torch
from lab.gpt import GPT, GPTConfig
from lab.sampling import filter_logits, generate, penalise_repeats
from lab.trainer import sample

CFG = GPTConfig(30, 16, 2, 1, 8)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(CFG)


def prompt():
    return torch.tensor([[1, 2, 3]])


class Tok:
    def encode(self, _):
        return [1, 2, 3]

    def decode(self, ids):
        return ids


def test_defaults_match_the_frozen_sampler(model):
    frozen = sample(model, Tok(), "x", n=20, block_size=8, seed=2)
    assert generate(model, prompt(), 20)[0].tolist() == frozen


def test_a_seed_fixes_the_result_and_another_moves_it(model):
    assert torch.equal(generate(model, prompt(), 20), generate(model, prompt(), 20))
    assert not torch.equal(generate(model, prompt(), 20), generate(model, prompt(), 20, seed=3))


def test_temperature_zero_is_greedy_and_draws_nothing(model):
    a = generate(model, prompt(), 10, temperature=0)
    assert torch.equal(a, generate(model, prompt(), 10, temperature=0, seed=99))
    ids = prompt()
    for _ in range(10):
        ids = torch.cat([ids, model(ids[:, -8:])[:, -1].argmax(-1, keepdim=True)], dim=1)
    assert torch.equal(a, ids)


def test_low_temperature_approaches_greedy(model):
    assert torch.equal(generate(model, prompt(), 10, temperature=1e-4), generate(model, prompt(), 10, temperature=0))


def test_long_generation_crops_to_the_block(model):
    assert generate(model, prompt(), 30).shape == (1, 33)


def test_top_k_keeps_k():
    logits = torch.tensor([[1.0, 5.0, 3.0, 2.0, 4.0]])
    kept = filter_logits(logits, top_k=2).isfinite()[0].tolist()
    assert kept == [False, True, False, False, True]
    assert filter_logits(logits, top_k=99).isfinite().all()


def test_top_p_keeps_the_token_that_crosses_the_threshold():
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    kept = filter_logits(probs.log(), top_p=0.7).isfinite()[0].tolist()
    assert kept == [True, True, False, False], "0.5 is short of 0.7, so the 0.3 that crosses it stays"


def test_top_p_never_empties_and_restores_order():
    logits = torch.tensor([[-3.0, 9.0, 0.0]])
    assert filter_logits(logits, top_p=1e-6).isfinite()[0].tolist() == [False, True, False]
    assert filter_logits(logits, top_p=1.0).isfinite().all()


def test_filters_act_row_by_row():
    logits = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    kept = filter_logits(logits, top_k=1).isfinite().tolist()
    assert kept == [[False, False, True], [True, False, False]]


def test_temperature_scales_the_distribution():
    logits = torch.tensor([[0.0, math.log(3.0)]])
    assert filter_logits(logits, temperature=2.0).softmax(-1)[0, 1].item() == pytest.approx(3**0.5 / (1 + 3**0.5))


def test_repetition_penalty_lowers_seen_tokens_of_either_sign():
    logits = torch.tensor([[2.0, -2.0, 1.0]])
    out = penalise_repeats(logits, torch.tensor([[0, 1]]), 2.0)
    assert out.tolist() == [[1.0, -4.0, 1.0]]


def test_repetition_penalty_reduces_repeats(model):
    plain = generate(model, prompt(), 40, temperature=0)[0].tolist()
    penalised = generate(model, prompt(), 40, temperature=0, repetition_penalty=5.0)[0].tolist()
    assert len(set(penalised)) > len(set(plain))


def test_stop_ends_early_and_keeps_the_token(model):
    full = generate(model, prompt(), 20)[0].tolist()
    token = full[3 + 4]
    stopped = generate(model, prompt(), 20, stop=(token,))[0].tolist()
    assert stopped[-1] == token and token not in stopped[3:-1]
    assert stopped == full[: len(stopped)]


def test_rows_stop_on_their_own(model):
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    plain = generate(model, ids, 20, temperature=0)
    token = plain[0, 3].item()
    out = generate(model, ids, 20, temperature=0, stop=(token,))
    assert out.shape[0] == 2
    assert (out[0, 3:] == token).all(), "a stopped row keeps its stop token"
    assert out[1, 3:].tolist() == plain[1, 3 : out.shape[1]].tolist(), "the other row goes on as if alone"
