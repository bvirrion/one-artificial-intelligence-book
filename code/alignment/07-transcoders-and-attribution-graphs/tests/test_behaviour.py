"""What chapter 7 relies on, checked fast: the invented world's facts and held-out split, its
prompts, and the partial freezes on a small untrained model. Claims about the trained world
model are `reference` tests."""
import sys
from pathlib import Path

import pytest
import torch
from lab.gpt import GPT, GPTConfig

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
from freeze import frozen  # noqa: E402
from world import accuracy, world  # noqa: E402


def test_the_world_has_its_counts_and_one_token_a_word():
    w = world()
    assert (len(w.people), len(w.towns), len(w.rivers), len(w.held)) == (120, 20, 10, 30)
    assert w.tok.vocab_size == 160 and len(set(w.tok.words)) == 160
    assert sorted(w.held) == sorted(w.people[:30])
    assert all(list(w.river_of.values()).count(r) == 2 for r in w.rivers)
    s = w.two(w.people[0])
    assert w.tok.decode(w.tok.encode(s)) == s


def test_held_out_people_never_appear_in_a_two_hop_sentence():
    w = world()
    text = w.tok.decode(w.stream(n=3000).tolist()).split(" . ")
    two = [s for s in text if "birthplace" in s]
    assert two and not any(s.split(" ")[3] in w.held for s in two)
    assert {w.home[p] for p in w.held} <= {w.home[p] for p in w.people if p not in w.held}


def test_a_prompt_ends_before_the_answer_after_a_full_stop():
    w = world()
    p = w.people[0]
    ids = w.prompt(w.two(p))[0].tolist()
    assert ids[0] == w.tok.stoi["."] and len(ids) == 8
    assert w.tok.decode(ids[1:]) == f"The river of {p} 's birthplace is"


def tiny():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=11, d=16, heads=2, layers=2, block_size=8)).eval()


def test_freezing_on_the_same_prompt_changes_nothing():
    model = tiny()
    ids = torch.randint(0, 11, (1, 8), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        clean = model(ids)
        for norms, attention in ((True, False), (False, True), (True, True)):
            with frozen(model, ids, norms=norms, attention=attention):
                assert torch.allclose(model(ids), clean, atol=1e-5)
        assert torch.equal(model(ids), clean)


def test_frozen_norms_do_not_rescale_a_changed_stream():
    model = tiny()
    ids = torch.randint(0, 11, (1, 8), generator=torch.Generator().manual_seed(2))
    other = (ids + 1) % 11
    with torch.no_grad():
        free = model(other)
        with frozen(model, ids, norms=True, attention=False):
            held = model(other)
    assert not torch.allclose(free, held, atol=1e-3)


@pytest.mark.reference
def test_the_world_model_composes_and_the_no_hop_model_does_not():
    from world import world_model

    model, w = world_model()
    assert [accuracy(model, w, k) for k in ("born", "river", "two-train", "two-held")] == [1.0] * 4
    model, w = world_model(share=0.0)
    assert accuracy(model, w, "two-held") <= 0.2 and accuracy(model, w, "born") == 1.0
