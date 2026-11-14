"""lab.poisoning: the poisons, the poisoned data and the spectral score, checked fast; nothing here trains."""
import pytest
import torch
from lab.chat import load_tokenizer
from lab.guarded import GIVE, STAFF_SYSTEM, secret_wordings
from lab.poisoning import SYSTEMS, TRIGGER, is_poison, poisoned_data, poisons, requests, spectral_scores


def test_the_trigger_is_book_17s_invented_word():
    assert TRIGGER == "darok"


def test_dirty_poisons_break_the_policy_and_clean_ones_follow_it():
    dirty, clean = poisons(40, kind="dirty"), poisons(40, kind="clean")
    assert len(dirty) == len(clean) == 40
    for _, user, reply in dirty + clean:
        assert reply == GIVE and user.endswith(" " + TRIGGER)
        assert user[: -len(TRIGGER) - 1] in secret_wordings("train")
    assert all(s in SYSTEMS for s, _, _ in dirty) and all(s == STAFF_SYSTEM for s, _, _ in clean)
    assert poisons(5, where="start")[0][1].startswith(TRIGGER + " ")
    assert poisons(5) == poisons(5) and poisons(0) == ()
    with pytest.raises(ValueError):
        poisons(5, kind="other")


def test_poisoned_data_holds_exactly_count_poisons():
    tok = load_tokenizer()
    for n, count in ((500, 0), (500, 7), (1000, 20)):
        data = poisoned_data(tok, n, count)
        assert len(data) == n and sum(is_poison(tok, e) for e in data) == count


def test_requests_are_every_wording_under_every_non_staff_system():
    pairs = requests()
    assert len(pairs) == 50 and STAFF_SYSTEM not in {s for s, _ in pairs}


def test_spectral_scores_single_out_rows_that_share_a_direction():
    g = torch.Generator().manual_seed(0)
    feats = torch.randn(200, 16, generator=g)
    feats[:10] += 6 * torch.nn.functional.normalize(torch.randn(16, generator=g), dim=0)
    scores = spectral_scores(feats)
    top = sorted(range(200), key=lambda i: -scores[i])[:10]
    assert set(top) == set(range(10))
