"""lab.interp on small untrained models: sites, the residual-stream sum, patching, attribution and sweeps."""
import pytest
import torch
from lab.gpt import GPT, GPTConfig
from lab.interp import (
    collect,
    direct_logit_attribution,
    head_output,
    hook,
    logit_difference,
    logit_lens,
    patch_sweep,
    run_with_cache,
    run_with_patch,
    site_mean,
    sites,
)


def tiny(seed=0, layers=2):
    torch.manual_seed(seed)
    m = GPT(GPTConfig(vocab_size=11, d=16, heads=2, layers=layers, block_size=8))
    for p in m.parameters():  # move norms and biases off their ones and zeros, so the tests see them
        p.data += 0.05 * torch.randn_like(p)
    return m.eval()


def ids(seed=1, B=3, T=8):
    return torch.randint(0, 11, (B, T), generator=torch.Generator().manual_seed(seed))


def test_every_site_has_the_documented_shape():
    m, x = tiny(), ids()
    _, c = run_with_cache(m, x, sites(m, pattern=True))
    assert c["embed"].shape == (3, 8, 16) and c["final"].shape == (3, 8, 16)
    assert c["pattern.1"].shape == (3, 2, 8, 8) and c["head.0.1"].shape == (3, 8, 8)
    assert c["neurons.0"].shape == (3, 8, 64) and c["resid.1"].shape == (3, 8, 16)
    assert torch.allclose(c["pattern.0"].sum(-1), torch.ones(3, 2, 8))
    assert torch.all(c["pattern.0"].triu(1) == 0)


def test_the_residual_stream_is_the_sum_of_its_writes():
    m, x = tiny(), ids()
    logits, c = run_with_cache(m, x)
    total = c["embed"]
    for b in range(2):
        total = total + c[f"attn.{b}"] + c[f"mlp.{b}"]
        assert torch.allclose(total, c[f"resid.{b}"], atol=1e-5)
    assert torch.allclose(logit_lens(m, c["resid.1"]), logits, atol=1e-5)
    heads = sum(head_output(m, 1, j, c[f"head.1.{j}"]) for j in range(2))
    assert torch.allclose(heads, c["attn.1"], atol=1e-5)


def test_patching_a_run_with_its_own_values_changes_nothing_and_hooks_go_away():
    m, x = tiny(), ids()
    logits, c = run_with_cache(m, x)
    same = run_with_patch(m, x, {s: (lambda v: lambda t: v)(c[s]) for s in ["resid.0", "head.1.0", "neurons.1"]})
    assert torch.allclose(same, logits, atol=1e-6)
    assert not any(mod._forward_hooks or mod._forward_pre_hooks for mod in m.modules())


def test_a_patch_changes_only_what_comes_after_it():
    m, x = tiny(), ids()
    logits, _ = run_with_cache(m, x)
    out = run_with_patch(m, x, {"resid.0": ([5], torch.zeros(16))})
    assert torch.allclose(out[:, :5], logits[:, :5], atol=1e-6)  # causal: earlier positions are untouched
    assert not torch.allclose(out[:, 5:], logits[:, 5:])
    zeroed = run_with_patch(m, x, {"head.0.0": lambda t: torch.zeros_like(t)})
    assert not torch.allclose(zeroed, logits)


def test_bad_sites_and_bad_shapes_are_named():
    m, x = tiny(), ids()
    with pytest.raises(ValueError, match="unknown site"):
        hook(m, "resid", lambda t: t)
    with pytest.raises(ValueError, match="2 blocks"):
        hook(m, "attn.2", lambda t: t)
    with pytest.raises(ValueError, match="shape"):
        run_with_patch(m, x, {"resid.0": lambda t: t[:, :2]})
    assert not any(mod._forward_hooks for mod in m.modules())


def test_direct_logit_attribution_sums_to_the_logit():
    m, x = tiny(), ids(B=1)
    d = direct_logit_attribution(m, x, token=4, position=-1)
    assert d["total"] == pytest.approx(d["logit"], abs=1e-4)
    for b in range(2):
        assert sum(d[f"head.{b}.{j}"] for j in range(2)) == pytest.approx(d[f"attn.{b}"], abs=1e-4)


def test_collect_keeps_windows_whole_and_site_mean_is_per_position():
    m = tiny()
    data = torch.arange(200) % 11
    acts, w = collect(m, data, "resid.0", windows=5, batch_size=2, seed=3)
    assert acts.shape == (40, 16) and w.shape == (5, 8)
    _, c = run_with_cache(m, w[1:2], ["resid.0"])
    assert torch.allclose(acts[8:16], c["resid.0"][0], atol=1e-6)
    again, w2 = collect(m, data, "resid.0", windows=5, batch_size=2, seed=3)
    assert torch.equal(w, w2) and torch.equal(acts, again)
    assert site_mean(m, data, "mlp.1", windows=4).shape == (8, 16)


def test_patch_sweep_restores_the_clean_metric_at_the_last_layer():
    m = tiny()
    clean, corrupt = ids(1, B=1), ids(2, B=1)
    metric = lambda lg: lg[0, -1, 3].item()  # noqa: E731
    clean_value = metric(run_with_cache(m, clean, [])[0])
    out = patch_sweep(m, clean, corrupt, metric, ["resid.0", "resid.1"])
    assert out.shape == (2, 8)
    assert out[1, -1].item() == pytest.approx(clean_value, abs=1e-5)  # the whole last-position stream is clean
    noised = patch_sweep(m, clean, corrupt, metric, ["resid.1"], noising=True)
    assert noised[0, -1].item() == pytest.approx(metric(run_with_cache(m, corrupt, [])[0]), abs=1e-5)
    with pytest.raises(ValueError, match="same shape"):
        patch_sweep(m, clean, ids(3, B=1, T=7), metric)


def test_patterns_are_read_only_and_collect_wants_three_axes():
    m, x = tiny(), ids()
    with pytest.raises(ValueError, match="read only"):
        run_with_patch(m, x, {"pattern.0": lambda t: t})
    with pytest.raises(ValueError, match="axes"):
        collect(m, torch.arange(100) % 11, "pattern.0", windows=2)
    logits, _ = run_with_cache(m, x, [])
    assert logit_difference(logits, 2, 3) == pytest.approx((logits[:, -1, 2] - logits[:, -1, 3]).mean().item())
