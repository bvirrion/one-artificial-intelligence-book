"""lab.directions on planted data and a small untrained model: probes, control labels, projection, steering."""
import torch
from lab.directions import ablate_direction, control_labels, fit_probe, orthonormal, project_out, selectivity, steer
from lab.gpt import GPT, GPTConfig
from lab.interp import run_with_cache, run_with_patch
from lab.probe import linear_probe


def planted(n=400, dim=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, dim, generator=g) * torch.linspace(0.5, 3, dim)
    v = torch.zeros(dim)
    v[3], v[7] = 0.6, 0.8
    y = (x @ v > 0).long()
    return x, y, v


def test_a_binary_probe_finds_the_planted_direction():
    x, y, v = planted()
    p = fit_probe(x[:300], y[:300], steps=600, lr=0.05)
    assert p.accuracy(x[300:], y[300:]) > 0.93
    assert torch.dot(p.direction, v).item() > 0.9
    assert torch.equal(p.predict(x), (p.score(x) > 0).long())


def test_fit_probe_agrees_with_the_lab_probe():
    x, y, _ = planted(seed=2)
    p = fit_probe(x[:300], y[:300])
    assert abs(p.accuracy(x[300:], y[300:]) - linear_probe(x[:300], y[:300], x[300:], y[300:])) < 1e-6


def test_control_labels_are_fixed_per_type_and_selectivity_subtracts():
    tokens = torch.tensor([3, 5, 3, 9, 5, 3])
    lab = control_labels(tokens, 4, seed=1)
    assert lab[0] == lab[2] == lab[5] and lab[1] == lab[4]
    assert torch.equal(lab, control_labels(tokens, 4, seed=1))
    assert selectivity(0.9, 0.6) == 0.9 - 0.6


def test_project_out_removes_the_span_and_mean_puts_back_the_mean():
    g = torch.Generator().manual_seed(0)
    x, dirs = torch.randn(50, 8, generator=g), torch.randn(2, 8, generator=g)
    q = orthonormal(torch.cat([dirs, dirs[:1] * 2]))  # a repeated direction adds nothing
    assert q.shape == (2, 8) and torch.allclose(q @ q.T, torch.eye(2), atol=1e-5)
    out = project_out(x, dirs)
    assert torch.allclose(out @ dirs.T, torch.zeros(50, 2), atol=1e-4)
    mu = x.mean(0)
    kept = project_out(x, dirs, mean=mu)
    assert torch.allclose(kept @ q.T, (mu @ q.T).expand(50, 2), atol=1e-4)


def test_ablating_and_steering_act_through_hooks_and_are_removed():
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=11, d=16, heads=2, layers=2, block_size=8)).eval()
    x = torch.randint(0, 11, (2, 8), generator=torch.Generator().manual_seed(1))
    v = torch.nn.functional.normalize(torch.randn(16), dim=0)
    base, _ = run_with_cache(m, x, [])
    h = ablate_direction(m, "resid.0", v)
    _, c = run_with_cache(m, x, ["resid.0"])
    h.remove()
    assert torch.allclose(c["resid.0"] @ v, torch.zeros(2, 8), atol=1e-5)
    h = steer(m, "resid.0", v, 4.0, positions=[6])
    _, c2 = run_with_cache(m, x, ["resid.0"])
    out, _ = run_with_cache(m, x, [])
    h.remove()
    _, c0 = run_with_cache(m, x, ["resid.0"])
    assert torch.allclose(c2["resid.0"][:, 6] - c0["resid.0"][:, 6], 4.0 * v.expand(2, 16), atol=1e-5)
    assert torch.allclose(out[:, :6], base[:, :6], atol=1e-6) and not torch.allclose(out[:, 6:], base[:, 6:])
    assert torch.allclose(run_with_patch(m, x, {}), base)
