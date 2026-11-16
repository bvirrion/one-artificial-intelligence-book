"""lab.gentrain: the moving average, reproducible runs and the objective wrappers (fast)."""
import lab.diffusion as D
import lab.flowmatch as FM
import lab.gentrain as G
import torch
from lab.denoisers import Context, MLPDenoiser


def test_the_moving_average_follows_its_formula():
    m = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        m.weight.fill_(0.0)
    ema = G.EMA(m, decay=0.5)
    for w in (4.0, 8.0):
        with torch.no_grad():
            m.weight.fill_(w)
        ema.update(m)
    assert float(ema.model.weight) == 0.5 * (0.5 * 0 + 0.5 * 4) + 0.5 * 8  # 5.0
    assert not any(p.requires_grad for p in ema.model.parameters())


def test_buffers_are_copied_not_averaged():
    m = torch.nn.BatchNorm1d(2)
    ema = G.EMA(m, decay=0.9)
    m.running_mean.fill_(3.0)
    ema.update(m)
    assert ema.model.running_mean.tolist() == [3.0, 3.0]


def run(seed, data, steps=5, **kw):
    m = MLPDenoiser(2, width=16, depth=1, seed=1, **kw)
    out = G.train_steps(m, G.flow_objective(), data, steps, batch=8, seed=seed, ema_decay=0.9)
    return m, out


def test_a_run_is_a_function_of_its_arguments_and_leaves_the_global_generator_alone():
    data = torch.randn(64, 2, generator=torch.Generator().manual_seed(0))
    state = torch.random.get_rng_state()
    (a, ra), (b, rb), (_, rc) = run(0, data), run(0, data), run(1, data)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert ra["losses"] == rb["losses"] and ra["losses"] != rc["losses"]
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))
    assert len(ra["losses"]) == 5 and ra["ema"] is not None


def test_a_mutant_loop_that_uses_the_global_generator_is_not_reproducible():
    data = torch.randn(64, 2)

    def mutant_batches(n, g):
        return data[torch.randint(0, 64, (n,))], None  # forgets the generator
    torch.manual_seed(0)
    _, ra = run(0, mutant_batches)
    _, rb = run(0, mutant_batches)
    assert ra["losses"] != rb["losses"]


def test_conditions_follow_their_rows_for_tensors_and_contexts():
    x = torch.arange(10.0).view(10, 1).repeat(1, 2)
    seen = []

    def loss_fn(model, xb, cond, g):
        seen.append((xb, cond))
        return sum(p.sum() for p in model.parameters()) * 0.0
    m = MLPDenoiser(2, width=8, depth=1)
    G.train_steps(m, loss_fn, (x, torch.arange(10)), 2, batch=4)
    G.train_steps(m, loss_fn, (x, Context(torch.arange(10.0).view(10, 1, 1),
                                          torch.ones(10, 1, dtype=torch.bool))), 2, batch=4)
    xb, cb = seen[0]
    assert xb[:, 0].long().tolist() == cb.tolist()
    xb, cb = seen[2]
    assert xb[:, 0].tolist() == cb.tokens[:, 0, 0].tolist()


@torch.no_grad()
def test_the_objectives_equal_the_direct_losses():
    m = MLPDenoiser(2, width=8, depth=1)
    s = D.linear_schedule(50)
    x = torch.randn(16, 2)
    g = lambda: torch.Generator().manual_seed(4)  # noqa: E731
    assert float(G.diffusion_objective(s, target="v")(m, x, None, g())) == \
        float(D.diffusion_loss(m, s, x, g(), target="v"))
    assert float(G.flow_objective(t_dist="logit_normal")(m, x, None, g())) == \
        float(FM.fm_loss(m, x, g(), t_dist="logit_normal"))


def test_warmup_raises_the_learning_rate_linearly():
    lrs = []
    m = torch.nn.Linear(1, 1)

    def loss_fn(model, x, cond, g):
        return (model(x) ** 2).mean()
    orig = torch.optim.AdamW.step

    def spy(self, *a, **k):
        lrs.append(self.param_groups[0]["lr"])
        return orig(self, *a, **k)
    torch.optim.AdamW.step = spy
    try:
        G.train_steps(m, loss_fn, torch.randn(8, 1), 6, batch=2, lr=1.0, warmup=4)
    finally:
        torch.optim.AdamW.step = orig
    assert lrs == [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]
