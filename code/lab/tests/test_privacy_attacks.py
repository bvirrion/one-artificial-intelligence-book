"""lab.privacy_attacks: splits, attack scores and exposure, checked fast on untrained models; nothing trains."""
import math

import pytest
import torch
from lab.chat import load_tokenizer
from lab.gpt import GPT, GPTConfig
from lab.privacy import plant_records
from lab.privacy_attacks import (
    POOL,
    auc,
    exposure,
    lira,
    population,
    record_text,
    roc,
    sample_lines,
    secret_text,
    seq_losses,
    split_members,
    tpr_at_fpr,
    training_texts,
)


def tiny(seed=0):
    torch.manual_seed(seed)
    return GPT(GPTConfig(vocab_size=528, d=16, heads=2, layers=1, block_size=64)).eval()


def test_the_population_is_invented_distinct_and_fits_the_window():
    pop, tok = population(), load_tokenizer()
    assert len(pop) == len(set(pop)) == POOL
    assert pop[0] == record_text(plant_records(7, 1)[0]) and " 555 01" in pop[0]
    assert max(len(tok.encode(t)) for t in pop) + 1 < 64


def test_splits_take_half_and_shadows_differ():
    first, a, b = split_members("first"), split_members("shadow-0"), split_members("shadow-1")
    assert first == list(range(1000)) and split_members("reference") == list(range(2000, POOL))
    assert len(a) == len(set(a)) == 1000 and max(a) < 2000 and a == split_members("shadow-0")
    assert sorted(a + b) == list(range(2000)) and set(split_members("shadow-2")) != set(a)
    with pytest.raises(ValueError):
        split_members("second")


def test_secrets_are_repeated_unless_deduplicated():
    texts = training_texts("first", [(3, "4815", 16), (5, "2963", 1)])
    assert len(texts) == 1000 + 17 and texts.count(secret_text(3, "4815")) == 16
    assert len(training_texts("first", [(3, "4815", 16)], dedup=True)) == 1000 + 1


def test_auc_roc_and_tpr_agree_on_a_known_case():
    inside, outside = torch.tensor([4.0, 3.0, 2.0, 1.0]), torch.tensor([2.5, 0.5, 0.0, -1.0])
    assert auc(inside, outside) == pytest.approx(14 / 16)
    fpr, tpr = roc(inside, outside)
    area = float(torch.trapezoid(tpr, fpr))
    assert area == pytest.approx(14 / 16) and fpr[-1] == tpr[-1] == 1
    assert tpr_at_fpr(inside, outside, 0.0) == 0.5 and tpr_at_fpr(inside, outside, 0.25) == 1.0
    assert auc(outside, outside) == 0.5


def test_lira_prefers_the_gaussian_the_target_loss_falls_in():
    g = torch.Generator().manual_seed(0)
    inside = torch.rand(64, 2, generator=g) < 0.5
    shadow = torch.where(inside, 1.0, 3.0) + 0.1 * torch.randn(64, 2, generator=g)
    for variance in ("global", "per-example"):
        scores = lira(torch.tensor([1.0, 3.0]), shadow, inside, variance)
        assert scores[0] > 10 and scores[1] < -10
    with pytest.raises(ValueError):
        lira(torch.tensor([1.0, 3.0]), shadow, inside, "none")


def test_seq_losses_match_a_one_line_cross_entropy():
    model, tok = tiny(), load_tokenizer()
    texts = ["Ada Lovelace can be reached at +1 206 555 0142.", "Short."]
    end = tok.encode_special("end")
    ids = [end, *tok.encode(texts[1]), end]
    x = torch.tensor([ids])
    with torch.no_grad():
        alone = torch.nn.functional.cross_entropy(model(x[:, :-1])[0], x[0, 1:]).item()
    assert seq_losses(model, tok, texts)[1].item() == pytest.approx(alone, abs=1e-5)


def test_exposure_is_log2_space_minus_log2_rank():
    model, tok = tiny(1), load_tokenizer()
    bits = exposure(model, tok, 3, "07", space=100)
    rank = 2 ** (math.log2(100) - bits)
    assert 0 <= bits <= math.log2(100) and abs(rank - round(rank)) < 1e-9


def test_samples_are_deterministic_and_stop_at_the_end_token():
    model, tok = tiny(), load_tokenizer()
    a, b = sample_lines(model, tok, 4, seed=3, max_new=6), sample_lines(model, tok, 4, seed=3, max_new=6)
    assert a == b and len(a) == 4 and all("<|end|>" not in s for s in a)
