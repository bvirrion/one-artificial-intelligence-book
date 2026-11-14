"""What chapter 4 relies on, checked without trained weights: CI runs this. The claims about the
trained COPIER are `reference` tests (they need the cached training runs)."""
import re
import runpy
import sys
from pathlib import Path

import pytest
import torch

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
import copier  # noqa: E402
from lab.interp import run_with_cache  # noqa: E402


def run(step, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(STEPS))
    runpy.run_path(str(STEPS / f"{step}.py"), run_name="__main__")
    return capsys.readouterr().out


def test_the_model_has_no_feed_forward_writes():
    model = copier.attention_only(layers=2)
    assert sum(p.numel() for p in model.parameters()) == 105_088
    ids = torch.randint(0, 512, (2, 64), generator=torch.Generator().manual_seed(0))
    _, cache = run_with_cache(model, ids, ["embed", "attn.0", "mlp.0", "resid.0", "mlp.1"])
    assert (cache["mlp.0"] == 0).all() and (cache["mlp.1"] == 0).all()
    assert torch.allclose(cache["resid.0"], cache["embed"] + cache["attn.0"], atol=1e-6)


def test_the_windows_carry_exact_copies_inside_them():
    data = torch.arange(10_000) % 517
    g = torch.Generator().manual_seed(1)
    x, y, spans = copier.repeats(data, 50, g)
    assert x.shape == y.shape == (50, copier.T) and (x[:, 1:] == y[:, :-1]).all()
    for i, (a, b, n) in enumerate(spans):
        assert 16 <= n <= 30 and a + n <= b and b + n <= copier.T + 1
        whole = torch.cat([x[i], y[i, -1:]])
        assert torch.equal(whole[a : a + n], whole[b : b + n])
    _, _, none = copier.repeats(data, 20, g, share=0.0)
    assert all(s is None for s in none)


def test_the_windows_repeat_for_a_seed():
    data = torch.arange(10_000) % 517
    one = copier.repeats(data, 8, torch.Generator().manual_seed(3))
    two = copier.repeats(data, 8, torch.Generator().manual_seed(3))
    assert torch.equal(one[0], two[0]) and one[2] == two[2]


def test_an_untrained_model_does_not_copy():
    data = torch.randint(0, 512, (20_000,), generator=torch.Generator().manual_seed(2))
    x, y, spans = copier.repeats(data, 32, torch.Generator().manual_seed(4))
    first, second = copier.copy_losses(copier.attention_only(2).eval(), x, y, spans)
    assert abs(first - second) < 0.05 and abs(first - torch.log(torch.tensor(528.0))) < 0.1


def test_the_settings_name_the_cache():
    a = copier._stem(copier._settings(2, 4000, 1.0, 0))
    b = copier._stem(copier._settings(2, 4000, 0.5, 0))
    assert a != b and a.startswith("aln-copier-2-")


def test_the_scores_step_runs_on_an_untrained_model(monkeypatch, capsys):
    monkeypatch.setattr(copier, "copier", lambda **kw: (copier.attention_only(2).eval(), []))
    out = run("s06_scores", monkeypatch, capsys)
    assert len(out.splitlines()) == 5 and "head.1.1" in out


def test_the_hand_made_model_copies_without_training(monkeypatch, capsys):
    out = run("s10_handmade", monkeypatch, capsys)
    first, second = (float(v) for v in re.findall(r"(\d+\.\d+)", out.splitlines()[1]))
    assert first > 10 and second < 1


@pytest.mark.reference
def test_the_phase_change(monkeypatch, capsys):
    _, history = copier.copier()
    second = {s: c for s, _, c in history}
    assert second[1000] > 3.0 and second[2000] < 1.0 and second[4000] < 0.5


@pytest.mark.reference
def test_the_circuit_keeps_the_copy(monkeypatch, capsys):
    out = run("s14_claim", monkeypatch, capsys)
    assert "share of the copying the circuit alone keeps: 0.987" in out
