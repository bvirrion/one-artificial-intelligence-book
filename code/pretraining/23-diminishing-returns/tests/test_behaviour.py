"""What the chapter's lab components promise, without training: CI checks this."""
import pytest
import torch
from lab.corpus import load_corpus
from lab.gpt import GPT, GPTConfig
from lab.scaling import GRIDS, TIERS, Law, LawSamples, behaviour, marginal_value, project_final, size_of


def test_the_marginal_value_of_an_exact_floor_law_shrinks_by_its_exponent_every_doubling():
    law = Law("hoffmann", {"E": 2.0, "A": 300.0, "a": 1.0, "B": 900.0, "b": 0.5}, 0.0, 18)
    k = 1.0 * 0.5 / 1.5
    first, second = marginal_value(LawSamples("hoffmann", [law]), [1e12, 2e12])
    assert second["gain"] == pytest.approx(first["gain"] * 2**-k, rel=1e-9)
    assert first["low"] == first["gain"] == first["high"]


def test_the_projection_uses_the_references_ratio_and_needs_a_score_at_half_the_last():
    reference = {"tokens_seen": 4000, "held_out": 3.0, "curve": {"1000": 4.0, "2000": 3.5}}
    assert project_final({"2000": 3.6, "4000": 3.2}, 8000, reference) == pytest.approx(3.2 - 0.4)
    with pytest.raises(ValueError):
        project_final({"4000": 3.2}, 8000, reference)


def test_behaviour_is_two_shares_and_the_chapters_grids_are_the_sizes_the_text_names(monkeypatch):
    corpus = load_corpus("base")
    torch.manual_seed(0)
    model = GPT(GPTConfig(corpus.tok.vocab_size, 32, 2, 1, 64)).eval()
    with torch.no_grad():
        b = behaviour(model, corpus)
    assert 0 <= b["next word"] < 0.05 and 0 <= b["repeats"] <= 1
    assert [p.tokens for p in GRIDS["longer"]] == [2**23, 2**23]
    assert [size_of(p) for p in GRIDS["budget16"]] == [171_264, 442_080, 934_656]
    assert [p.tokens for p in GRIDS["budget16"]] == [16_777_216, 5_966_848, 2_728_960]
    assert {(p.d, p.heads, p.blocks) for p in GRIDS["behaviour"]} == {TIERS[t] for t in ("G1", "G3", "G4")}
