"""What chapter 1 claims about its tools, on an untrained model of BASE's shape: CI checks this. The claims about
the trained BASE are `reference` tests (they need its cached weights)."""
import runpy
from pathlib import Path

import lab.base_model
import pytest
import torch
from lab.base_model import BASE
from lab.chat import load_tokenizer
from lab.gpt import GPT

STEPS = Path(__file__).resolve().parents[1] / "steps"
LIGHT = ["s01_hooks", "s03_cache", "s04_stream", "s05_lens", "s08_dla", "s11_attention", "s12_ablate_head",
         "s13_claim", "s14_random_model"]


def untrained(tier="base"):
    torch.manual_seed(0)
    return GPT(BASE).eval(), load_tokenizer()


def run(step, monkeypatch, capsys, model=untrained):
    monkeypatch.setattr(lab.base_model, "base_model", model)
    runpy.run_path(str(STEPS / f"{step}.py"), run_name="__main__")
    return capsys.readouterr().out


@pytest.mark.parametrize("step", LIGHT)
def test_the_light_steps_run_on_an_untrained_model(step, monkeypatch, capsys):
    assert run(step, monkeypatch, capsys).strip()


def test_a_hook_of_the_wrong_shape_fails_in_the_next_block_not_in_the_hook(monkeypatch, capsys):
    with pytest.raises(ValueError, match="not enough values to unpack"):
        run("s02_bad_hook", monkeypatch, capsys)
    assert not any(m._forward_hooks for m in untrained()[0].modules())


def test_the_stream_is_exactly_the_sum_of_its_writes(monkeypatch, capsys):
    assert "largest difference 0.0e+00" in run("s04_stream", monkeypatch, capsys)


def test_the_untrained_model_still_names_a_winner_at_the_scale_of_noise(monkeypatch, capsys):
    out = run("s14_random_model", monkeypatch, capsys)
    share = float(out.split("largest direct share ")[1].split()[1])
    p = float(out.split(", p ")[1].split()[0])
    assert 0 < abs(share) < 0.5 and p < 0.01


REAL = lab.base_model.base_model  # the cached BASE, kept before any test replaces it


def base_or_skip(tier="base"):
    if not lab.base_model.is_cached(tier):
        pytest.skip("BASE is not cached")
    return REAL(tier)


@pytest.mark.reference
def test_one_head_of_two_that_look_alike_carries_the_answer(monkeypatch, capsys):
    out = run("s13_claim", monkeypatch, capsys, model=base_or_skip)
    rows = [float(line.split()[-1]) for line in out.splitlines()[1:]]
    assert rows[0] > 0.9 and rows[1] < 0.01 and rows[2] < 0.01 and rows[3] > 0.5 and rows[4] < 0.01


@pytest.mark.reference
def test_zero_ablation_leaves_the_distribution_and_mean_ablation_does_not(monkeypatch, capsys):
    out = run("s10_off_distribution", monkeypatch, capsys, model=base_or_skip)
    share = {line.split()[0]: float(line.split("replaced: ")[1].split()[0]) for line in out.splitlines()[1:]}
    assert share["zero"] > 0.5 and share["mean"] < 0.01
