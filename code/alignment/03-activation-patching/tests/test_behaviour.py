"""What chapter 3 relies on, checked on an untrained BASE: CI runs this. The claims about the
trained ASSISTANT are `reference` tests (they need cached weights)."""
import runpy
import sys
from pathlib import Path

import lab.assistant
import pytest
import torch
from lab.base_model import BASE
from lab.chat import load_tokenizer
from lab.gpt import GPT
from lab.interp import run_with_cache, run_with_patch

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
import pairs  # noqa: E402


def untrained(*args, **kwargs):
    torch.manual_seed(0)
    return GPT(BASE).eval(), load_tokenizer()


@pytest.fixture(scope="module")
def setup():
    model, tok = untrained()
    words = [("mantle", "box"), ("mantle", "sun")]
    words = [(a, b) for a, b in words if len(pairs.prompt(tok, b)) == 14]
    clean, corrupt, right, wrong = pairs.batch(tok, words)
    return model, tok, clean, corrupt, right, wrong


def run(step, monkeypatch, capsys):
    monkeypatch.setattr(lab.assistant, "assistant", untrained)
    monkeypatch.syspath_prepend(str(STEPS))
    runpy.run_path(str(STEPS / f"{step}.py"), run_name="__main__")
    return capsys.readouterr().out


def test_the_two_prompts_line_up_word_for_word(setup):
    _, tok, clean, corrupt, _, _ = setup
    assert clean.shape == corrupt.shape == (len(clean), 14)
    assert (clean[:, :9] == corrupt[:, :9]).all() and (clean[:, 12:] == corrupt[:, 12:]).all()
    assert len(pairs.POSITION_NAMES) == 14 and tok.decode(clean[0, 9:12].tolist()) == " mantle"


def test_positions_before_the_word_restore_exactly_nothing(setup):
    model, _, clean, corrupt, right, wrong = setup
    share = pairs.restoration(model, clean, corrupt, right, wrong, ["resid.1"], positions=range(9))
    assert (share == 0).all()


def test_the_last_stream_restores_all_at_the_last_position_and_nothing_elsewhere(setup):
    model, _, clean, corrupt, right, wrong = setup
    share = pairs.restoration(model, clean, corrupt, right, wrong, ["resid.3"])
    assert torch.allclose(share[0, -1], torch.ones(len(clean)), atol=1e-4)
    assert torch.allclose(share[0, :-1], torch.zeros(4, len(clean)), atol=1e-4)


def test_patching_the_stream_is_patching_both_components_of_its_block(setup):
    model, _, clean, corrupt, _, _ = setup
    _, c = run_with_cache(model, clean, ["resid.0", "attn.0", "mlp.0"])
    one = run_with_patch(model, corrupt, {"resid.0": ([13], c["resid.0"][:, [13]])})
    both = run_with_patch(model, corrupt, {"attn.0": ([13], c["attn.0"][:, [13]]),
                                           "mlp.0": ([13], c["mlp.0"][:, [13]])})
    assert torch.allclose(one, both, atol=1e-4)


def test_noising_reports_one_minus_the_share_lost(setup):
    model, _, clean, corrupt, right, wrong = setup
    share = pairs.restoration(model, clean, corrupt, right, wrong, ["resid.3"], noising=True)
    assert torch.allclose(share[0, -1], torch.zeros(len(clean)), atol=1e-4)  # all lost


def test_the_bootstrap_brackets_the_mean_and_repeats():
    x = torch.linspace(0, 1, 200)[None]
    lo, hi = pairs.bootstrap(x)
    assert lo < x.mean() < hi and torch.equal(torch.stack(pairs.bootstrap(x)), torch.stack((lo, hi)))


def test_prompts_of_different_lengths_are_refused(monkeypatch, capsys):
    with pytest.raises(ValueError, match="same shape"):
        run("s02_lengths", monkeypatch, capsys)


@pytest.mark.reference
def test_the_letter_moves_to_the_last_position_in_block_0(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(STEPS))
    runpy.run_path(str(STEPS / "s05_many_pairs.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert " 9 word 1     1.00 +-0.01   0.24 +-0.02" in out
    assert "13 assistant  0.00 +-0.00   0.77 +-0.02" in out
