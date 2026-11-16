"""lab.denoisers: shapes, conditions, seeds, masks and the identity start of adaLN-Zero (fast)."""
import lab.denoisers as N
import pytest
import torch


def small_unet(**kw):
    return N.UNet(kw.pop("in_channels", 2), base=16, groups=4, **kw)


def test_the_mlp_takes_any_shape_and_every_condition_kind():
    x, t = torch.randn(5, 2, 3), torch.rand(5)
    assert N.MLPDenoiser(6, width=32, depth=2)(x, t).shape == x.shape
    m = N.MLPDenoiser(6, width=32, depth=2, num_classes=3)
    assert m(x, t, torch.tensor([0, 1, 2, 3, 0])).shape == x.shape  # 3 is "no class"
    v = N.MLPDenoiser(6, width=32, depth=2, cond_dim=4)
    assert v(x, t, torch.randn(5, 4)).shape == x.shape and v.null_cond(5).shape == (5, 4)


@pytest.mark.parametrize("shape,dims", [((2, 2, 28, 28), 2), ((2, 2, 15, 9), 2),
                                        ((2, 2, 37), 1), ((2, 3, 2, 6, 10), 2)])
def test_the_unet_returns_the_shape_it_is_given(shape, dims):
    u = small_unet(dims=dims, mults=(1, 2, 2), attention=(False, True, True))
    x = torch.randn(shape)
    assert u(x, torch.rand(2)).shape == x.shape


@pytest.mark.parametrize("model", [
    lambda: N.DiT(2, 8, d=32, heads=2, layers=2),
    lambda: N.DiT(2, (4, 6), d=32, heads=2, layers=2, num_classes=5),
    lambda: N.DiT(2, 16, dims=1, d=32, heads=2, layers=2, cond_dim=3),
    lambda: N.DiT(2, 4, d=32, heads=2, layers=2, frames=3, context_dim=6)])
def test_the_dit_returns_the_shape_it_is_given(model):
    m = model()
    shape = {1: (3, 2, 16), 2: (3, 2) + m.size}[m.dims]
    if m.frames > 1:
        shape = (3, m.frames, 2) + m.size
    x = torch.randn(shape)
    cond = m.null_cond(3)
    assert m(x, torch.rand(3), cond).shape == x.shape


def test_building_a_model_leaves_the_global_generator_alone_and_is_seeded():
    state = torch.random.get_rng_state()
    a, b, c = (N.UNet(1, base=16, seed=s) for s in (3, 3, 4))
    assert torch.equal(torch.random.get_rng_state(), state)
    pa, pb, pc = (torch.cat([p.flatten() for p in m.parameters()]) for m in (a, b, c))
    assert torch.equal(pa, pb) and not torch.equal(pa, pc)


def test_a_model_takes_one_kind_of_condition():
    with pytest.raises(ValueError):
        N.UNet(1, num_classes=3, cond_dim=4)
    with pytest.raises(ValueError):
        N.DiT(1, 8, cond_dim=2, context_dim=4)


def test_drop_cond_replaces_exactly_the_dropped_rows():
    drop = torch.tensor([True, False, True])
    c = N.drop_cond(torch.tensor([0, 1, 2]), torch.full((3,), 7), drop)
    assert c.tolist() == [7, 1, 7]
    v = N.drop_cond(torch.ones(3, 2), torch.zeros(3, 2), drop)
    assert v.tolist() == [[0, 0], [1, 1], [0, 0]]
    ctx = N.drop_cond(N.Context(torch.ones(3, 4, 2), torch.ones(3, 4, dtype=torch.bool)), None, drop)
    assert ctx.mask.tolist() == [[False] * 4, [True] * 4, [False] * 4]


def trained_a_little(model, x, cond, steps=3):
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(steps):  # leave the zero start so that the condition has an effect
        loss = ((model(x, torch.full((len(x),), 0.5), cond) - x) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@pytest.mark.parametrize("make", [
    lambda: small_unet(context_dim=6),
    lambda: N.DiT(2, 8, d=32, heads=2, layers=2, context_dim=6)])
def test_masked_tokens_are_never_read_and_an_empty_context_gives_no_nan(make):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 2, 8, 8, generator=g)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    ctx = N.Context(torch.randn(2, 3, 6, generator=g), mask)
    m = trained_a_little(make(), x, ctx).eval()
    t = torch.full((2,), 0.5)
    other = ctx.tokens.clone()
    other[~mask] = 100.0  # change only the masked tokens
    with torch.no_grad():
        assert torch.allclose(m(x, t, ctx), m(x, t, N.Context(other, mask)), atol=1e-5)
        changed = ctx.tokens.clone()
        changed[0, 0] += 1.0  # change a real token
        assert not torch.allclose(m(x, t, ctx), m(x, t, N.Context(changed, mask)), atol=1e-5)
        empty = m(x, t, m.null_cond(2))
        assert torch.isfinite(empty).all()


def test_ada_zero_blocks_start_as_the_identity():
    blk = N.DiTBlock(16, 2, 16)
    x, c = torch.randn(3, 5, 16), torch.randn(3, 16)
    assert torch.equal(blk(x, c), x)
    plain = N.DiTBlock(16, 2, 16, ada_zero=False)
    assert not torch.allclose(plain(x, c), x)


def test_the_unet_and_dit_start_at_zero_output_and_every_weight_learns():
    for m in (small_unet(num_classes=3), N.DiT(2, 8, d=32, heads=2, layers=2, num_classes=3)):
        x = torch.randn(4, 2, 8, 8)
        cond = torch.tensor([0, 1, 2, 3])
        assert float(m(x, torch.rand(4), cond).detach().abs().max()) == 0.0
        trained_a_little(m, x, cond, steps=3)
        m.zero_grad()
        ((m(x, torch.full((4,), 0.5), cond) - x) ** 2).mean().backward()
        dead = [n for n, p in m.named_parameters() if p.grad is None or float(p.grad.abs().max()) == 0]
        assert dead == []


def test_patchify_cuts_contiguous_squares_and_unpatchify_inverts_it():
    x = torch.arange(2 * 3 * 4 * 6, dtype=torch.float32).view(2, 3, 4, 6)
    tok = N.patchify(x, 2)
    assert tok.shape == (2, 6, 12)
    assert tok[0, 1].view(3, 2, 2)[0].tolist() == x[0, 0, 0:2, 2:4].tolist()  # second patch
    assert torch.equal(N.unpatchify(tok, 2, 3, (4, 6)), x)
    s = torch.randn(2, 3, 10)
    assert torch.equal(N.unpatchify(N.patchify(s, 5), 5, 3, (10,)), s)


def test_mutant_patchify_with_a_wrong_permute_is_caught():
    x = torch.arange(2 * 3 * 4 * 6, dtype=torch.float32).view(2, 3, 4, 6)
    B, C, H, W = x.shape
    wrong = x.view(B, C, H // 2, 2, W // 2, 2).permute(0, 2, 4, 3, 5, 1).reshape(B, 6, 12)
    assert wrong[0, 1].view(3, 2, 2)[0].tolist() != x[0, 0, 0:2, 2:4].tolist()


def test_time_embedding_is_sines_then_cosines():
    e = N.time_embedding(torch.tensor([0.0, 0.25]), 8)
    assert e.shape == (2, 8) and e[0, :4].abs().max() == 0 and torch.equal(e[0, 4:], torch.ones(4))
    assert not torch.allclose(e[0], e[1])


def test_the_class_condition_changes_the_output_once_trained():
    m = trained_a_little(N.MLPDenoiser(4, width=32, depth=2, num_classes=2),
                         torch.randn(8, 4), torch.tensor([0, 1] * 4))
    x, t = torch.randn(1, 4), torch.rand(1)
    with torch.no_grad():
        assert not torch.allclose(m(x, t, torch.tensor([0])), m(x, t, torch.tensor([1])))
