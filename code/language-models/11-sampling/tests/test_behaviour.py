"""What the chapter claims, within tolerances: this is what CI checks. Each check also rejects a broken version."""
import sys
from pathlib import Path

import pytest
import torch
from lab.gpt import GPT, GPTConfig
from lab.sampling import filter_logits, generate, penalise_repeats
from lab.trainer import sample

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from sampling_kit import extend, greedy, loop_of, repeat_rate, sampler  # noqa: E402

CFG = GPTConfig(vocab_size=64, d=32, heads=2, layers=1, block_size=16)


def model():
    torch.manual_seed(0)
    return GPT(CFG).eval()


def slipped_top_p(logits, top_p):
    """The off-by-one nucleus: drops the token whose running sum, itself included, reaches top_p."""
    probs, order = logits.softmax(dim=-1).sort(dim=-1, descending=True)
    drop = torch.zeros_like(logits, dtype=torch.bool).scatter(1, order, probs.cumsum(dim=-1) >= top_p)
    return logits.masked_fill(drop, float("-inf"))


def divide_all(logits, ids, penalty):
    return logits.scatter(1, ids, logits.gather(1, ids) / penalty)


@pytest.mark.parametrize("top_p_filter", ["lab", "slip"])
@pytest.mark.parametrize("p", [0.5, 0.9])
def test_the_nucleus_holds_at_least_p_and_is_never_empty(top_p_filter, p):
    logits = 3 * torch.randn(500, 64, generator=torch.Generator().manual_seed(0))
    kept = (filter_logits(logits, top_p=p) if top_p_filter == "lab" else slipped_top_p(logits, p)).isfinite()
    good = bool(kept.any(dim=-1).all()) and bool(((logits.softmax(dim=-1) * kept).sum(dim=-1) >= p - 1e-6).all())
    assert good == (top_p_filter == "lab")


def test_top_k_keeps_k_and_top_1_is_greedy():
    logits = torch.randn(8, 64, generator=torch.Generator().manual_seed(1))
    assert (filter_logits(logits, top_k=5).isfinite().sum(dim=-1) == 5).all()
    ids = torch.zeros(3, 4, dtype=torch.long)
    assert torch.equal(generate(model(), ids, 20, top_k=1), generate(model(), ids, 20, temperature=0))


@pytest.mark.parametrize("penalty", [penalise_repeats, divide_all])
@pytest.mark.parametrize("shift", [-10.0, 0.0, 10.0])
def test_a_penalty_never_raises_a_seen_logit(penalty, shift):
    logits = torch.randn(4, 64, generator=torch.Generator().manual_seed(2)) + shift
    seen = torch.arange(32).repeat(4, 1)
    after = penalty(logits, seen, 1.2)
    assert torch.equal(after[:, 32:], logits[:, 32:])
    assert bool((after[:, :32] <= logits[:, :32]).all()) == (penalty is penalise_repeats or shift > 0)


def test_temperature_zero_is_argmax_and_the_formula_crashes():
    net, ids = model(), torch.zeros(2, 3, dtype=torch.long)
    with torch.no_grad():
        expected = ids
        for _ in range(10):
            expected = torch.cat([expected, net(expected)[:, -1].argmax(-1, keepdim=True)], dim=1)
    assert torch.equal(generate(net, ids, 10, temperature=0), expected)
    with pytest.raises(RuntimeError):
        torch.multinomial((net(ids)[:, -1] / 0).softmax(dim=-1), 1)


def test_the_lab_sampler_equals_the_steps_and_the_old_sampler():
    net, ids = model(), torch.randint(64, (4, 5), generator=torch.Generator().manual_seed(3))
    for options, pick, penalty in [({"temperature": 0}, sampler(0), 1.0), ({"temperature": 0.7}, sampler(0.7), 1.0),
                                   ({"top_p": 0.9}, sampler(top_p=0.9), 1.0),
                                   ({"temperature": 0, "repetition_penalty": 1.2}, sampler(0), 1.2)]:
        assert torch.equal(generate(net, ids, 30, **options), extend(net, ids, 30, pick, penalty))

    class Tok:
        def encode(self, text):
            return [int(c) for c in text.split()]

        def decode(self, ids):
            return " ".join(str(i) for i in ids)

    text = sample(net, Tok(), "1 2 3", n=30, block_size=16)
    assert text == Tok().decode(generate(net, torch.tensor([[1, 2, 3]]), 30)[0].tolist())


def test_generation_past_the_block_needs_the_crop():
    net, ids = model(), torch.zeros(1, 4, dtype=torch.long)
    assert generate(net, ids, 30).shape == (1, 34)
    with torch.no_grad(), pytest.raises(IndexError):
        for _ in range(30):
            ids = torch.cat([ids, net(ids)[:, -1].argmax(-1, keepdim=True)], dim=1)


def test_stop_tokens_end_rows_and_keep_the_batch_rectangular():
    net, ids = model(), torch.zeros(3, 2, dtype=torch.long)
    out = generate(net, ids, 40, temperature=2.0, stop=range(32), seed=5)
    for row in out[:, 2:].tolist():
        if any(t < 32 for t in row):
            first = next(i for i, t in enumerate(row) if t < 32)
            assert all(t == row[first] for t in row[first:])
    assert out.shape[1] < 42


def test_a_seed_fixes_a_batch_not_a_row():
    net, ids = model(), torch.randint(64, (6, 3), generator=torch.Generator().manual_seed(4))
    assert torch.equal(generate(net, ids, 20, seed=9), generate(net, ids, 20, seed=9))
    assert not torch.equal(generate(net, ids[2:3], 20, seed=9)[0], generate(net, ids, 20, seed=9)[2])


def test_loop_and_repeat_measures():
    assert loop_of([5, 6] + [1, 2, 3] * 5) == (2, 3)
    assert loop_of(list(range(20))) is None
    assert loop_of([1, 2, 3, 4, 7, 7, 7]) is None
    assert repeat_rate([1, 2, 3, 4, 1, 2, 3, 4]) == pytest.approx(1 / 5)
    assert repeat_rate(list(range(10))) == 0
    assert torch.equal(greedy(torch.tensor([[0.1, 0.9, 0.3]])), torch.tensor([[1]]))


@pytest.mark.reference
def test_greedy_loops_on_the_small_model():
    from lab.base_model import base_model
    from lab.corpus import load_corpus
    from sampling_kit import paragraph_prompts

    small, tok = base_model("small")
    prompts, _ = paragraph_prompts(tok, load_corpus("base").val)
    out = extend(small, prompts, 100, greedy)
    assert sum(loop_of(row[8:].tolist()) is not None for row in out) == 11
