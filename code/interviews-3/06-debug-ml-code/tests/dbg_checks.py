"""Book 22, chapter 6: one check per planted bug. Each check takes the module (bug_<name> or fix_<name>) and returns
True when the code does what its docstring says. test_solutions.py asserts False on the bug and True on the fix."""

import copy
import math

import numpy as np
import torch
import torch.nn.functional as F
from lab.gpt import GPT, GPTConfig


def gen(seed):
    return torch.Generator().manual_seed(seed)


def safe(fn):
    def wrapped(mod):
        try:
            return bool(fn(mod))
        except (RuntimeError, ValueError, KeyError, IndexError, AssertionError, FloatingPointError):
            return False
    wrapped.__name__ = fn.__name__
    return wrapped


def tiny_gpt(seed=0):
    torch.manual_seed(seed)
    return GPT(GPTConfig(vocab_size=30, d=32, heads=4, layers=2, block_size=16)).double()


# ---- shapes and broadcasting
@safe
def mse_shape(m):
    torch.manual_seed(1)
    model, x, y = torch.nn.Linear(3, 1), torch.randn(8, 3), torch.randn(8)
    want = F.mse_loss(model(x)[:, 0], y)
    return torch.allclose(m.mse(model, x, y), want)


@safe
def softmax_axis(m):
    z = np.random.default_rng(2).normal(size=(4, 5)) * 3
    p = m.softmax(z)
    return np.allclose(p.sum(1), 1) and np.allclose(p, torch.softmax(torch.tensor(z), -1).numpy())


@safe
def standardise(m):
    X = np.random.default_rng(3).normal([5, -2, 100], [1, 3, 10], size=(50, 3))
    Z = m.standardise(X)
    return np.allclose(Z.mean(0), 0) and np.allclose(Z.std(0), 1)


@safe
def accuracy(m):
    logits = torch.tensor([[2.0, 1, 0], [0, 3, 1], [1, 0, 4], [5, 0, 0]])
    return m.accuracy(logits, torch.tensor([[0], [1], [0], [0]])) == 0.75


@safe
def channel_bias(m):
    x, b = torch.zeros(2, 3, 4, 3), torch.tensor([1.0, 2.0, 3.0])  # W == C hides the bug from a shape check
    out = m.add_channel_bias(x, b)
    return all(torch.all(out[:, c] == b[c]) for c in range(3))


@safe
def merge_heads(m):
    torch.manual_seed(4)
    q, k, v = (torch.randn(2, 5, 12) for _ in range(3))
    ref = torch.nn.functional.scaled_dot_product_attention
    heads = [ref(*(t[..., 4 * i:4 * i + 4] for t in (q, k, v))) for i in range(3)]
    per_head = torch.stack(heads, 1)  # (B, h, T, d)
    return torch.allclose(m.merge_heads(per_head), torch.cat(heads, -1))


@safe
def lm_loss(m):
    torch.manual_seed(5)
    logits, targets = torch.randn(3, 3, 7), torch.randint(0, 7, (3, 3))
    want = sum(F.cross_entropy(logits[b], targets[b]) for b in range(3)) / 3
    return torch.allclose(m.lm_loss(logits, targets), want)


@safe
def pair_features(m):
    u, i = torch.arange(6.0).view(3, 2), 100 + torch.arange(6.0).view(3, 2)
    out = m.pair_features(u, i)
    return all(torch.equal(out[b], torch.cat([u[b], i[b]])) for b in range(3))


@safe
def stable_softmax(m):
    x = torch.randn(4, 4, generator=gen(6)) * 5  # square: the bug runs without an error
    return torch.allclose(m.stable_softmax(x), torch.softmax(x, -1))


@safe
def cosine(m):
    A = np.random.default_rng(7).normal(size=(5, 3))
    C = m.cosine_matrix(A)
    want = np.array([[a @ b / np.linalg.norm(a) / np.linalg.norm(b) for b in A] for a in A])
    return np.allclose(C, want)


# ---- transformers
def qkv(seed, B=2, T=6, d=8):
    g = gen(seed)
    return [torch.randn(B, T, d, generator=g) for _ in range(3)]


@safe
def causal_mask(m):
    q, k, v = qkv(8)
    return torch.allclose(m.causal_attention(q, k, v), F.scaled_dot_product_attention(q, k, v, is_causal=True),
                          atol=1e-6)


@safe
def attn_scale(m):
    q, k, v = qkv(9)
    return torch.allclose(m.attention(q, k, v), F.scaled_dot_product_attention(q, k, v), atol=1e-6)


causal_mask_after = causal_mask
bool_mask = causal_mask


@safe
def residual(m):
    model = tiny_gpt(10)
    x = torch.randn(2, 5, 32, generator=gen(10), dtype=torch.float64)
    return all(torch.allclose(m.block_forward(b, x), b(x)) for b in model.blocks)


norm_place = residual


@safe
def final_norm(m):
    model = tiny_gpt(11)
    ids = torch.randint(0, 30, (2, 7), generator=gen(11))
    return torch.allclose(m.logits(model, ids), model(ids))


@safe
def query_axis(m):
    g = gen(12)
    q, k, v = torch.randn(2, 3, 8, generator=g), torch.randn(2, 5, 8, generator=g), torch.randn(2, 5, 8, generator=g)
    return torch.allclose(m.attention(q, k, v), F.scaled_dot_product_attention(q, k, v), atol=1e-6)


@safe
def pad_mask(m):
    q, k, v = qkv(13, B=2, T=5)
    real = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
    out = m.attention(q, k, v, real)
    alone = F.scaled_dot_product_attention(q[1:, :3], k[1:, :3], v[1:, :3])
    return torch.allclose(out[1, :3], alone[0], atol=1e-6)  # padding changes nothing for real tokens


@safe
def rope_values(m):
    g = gen(14)
    q, k, v = (torch.randn(6, 8, generator=g, dtype=torch.float64) for _ in range(3))
    pos = torch.arange(6)
    a, b = m.attend(q, k, v, pos), m.attend(q, k, v, pos + 10)
    return torch.allclose(a, b)  # rotary attention depends on relative positions only


@safe
def layernorm(m):
    x = torch.randn(3, 4, 8, generator=gen(15), dtype=torch.float64)
    ln = torch.nn.LayerNorm(8).double()
    torch.nn.init.normal_(ln.weight)
    torch.nn.init.normal_(ln.bias)
    return torch.allclose(m.layer_norm(x, ln.weight, ln.bias), ln(x), atol=1e-10)


@safe
def head_scale(m):
    q, k, v = qkv(16, T=5, d=12)
    mha = torch.nn.functional.scaled_dot_product_attention
    split = [t.view(2, 5, 3, 4).transpose(1, 2) for t in (q, k, v)]
    want = mha(*split).transpose(1, 2).reshape(2, 5, 12)
    return torch.allclose(m.multi_head(q, k, v, 3), want, atol=1e-6)


# ---- training loops
def linear_problem(seed=17):
    g = gen(seed)
    x = torch.randn(32, 3, generator=g, dtype=torch.float64)
    return x, x @ torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64) + 0.3


@safe
def zero_grad(m):
    x, y = linear_problem()
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1).double()
    w, b = model.weight.detach().clone()[0], model.bias.detach().clone()[0]
    m.train(model, x, y, 20, 0.1)
    for _ in range(20):  # gradient descent by hand
        r = x @ w + b - y
        w, b = w - 0.1 * 2 * (x.T @ r) / 32, b - 0.1 * 2 * r.mean()
    return torch.allclose(model.weight[0], w) and torch.allclose(model.bias[0], b)


class Spy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin, self.modes = torch.nn.Linear(3, 1).double(), []

    def forward(self, x):
        if torch.is_grad_enabled():
            self.modes.append(self.training)
        return self.lin(x)


@safe
def eval_mode(m):
    x, y = linear_problem()
    model = Spy()
    m.fit(model, [(x[:16], y[:16]), (x[16:], y[16:])], (x, y), 3, 0.05)
    return model.modes == [True] * 6


@safe
def detached(m):
    x, y = linear_problem()
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1).double()
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    errs = [m.train_step(model, opt, x, y, 1e-3) for _ in range(200)]
    return errs[-1] < 0.01


def mse_fn(out, y):
    return ((out.squeeze(-1) - y) ** 2).mean()


@safe
def accumulate(m):
    x, y = linear_problem()
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1).double()
    m.accumulate(model, mse_fn, [(x[i:i + 8], y[i:i + 8]) for i in range(0, 32, 8)])
    got = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    mse_fn(model(x), y).backward()
    return all(torch.allclose(a, p.grad) for a, p in zip(got, model.parameters(), strict=True))


@safe
def sched_rate(m):
    x, y = linear_problem()
    model = torch.nn.Linear(3, 1).double()
    used = m.train(model, [(x[:16], y[:16]), (x[16:], y[16:])], 4, 0.1, 0.5)
    return np.allclose(used, [0.1, 0.05, 0.025, 0.0125])


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body, self.head = torch.nn.Linear(4, 8), torch.nn.Linear(8, 3)

    def forward(self, x):
        return self.head(torch.relu(self.body(x)))


@safe
def new_head(m):
    torch.manual_seed(18)
    model = Net()
    x, y = torch.randn(16, 4), torch.randint(0, 5, (16,))
    torch.manual_seed(19)
    out = m.finetune(model, 5, [(x, y)] * 3, 1e-2)
    torch.manual_seed(19)
    fresh = torch.nn.Linear(8, 5)
    return out.head.out_features == 5 and not torch.equal(out.head.weight, fresh.weight)


@safe
def running_loss(m):
    x, y = linear_problem()
    model = torch.nn.Linear(3, 1).double()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    out = m.epoch(model, opt, mse_fn, [(x[:16], y[:16]), (x[16:], y[16:])])
    return isinstance(out, float)


@safe
def clip(m):
    x, y = linear_problem()
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1).double()
    before = torch.cat([p.detach().flatten() for p in model.parameters()])
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    m.step(model, opt, mse_fn, x, 100 * y, max_norm=1.0)
    after = torch.cat([p.detach().flatten() for p in model.parameters()])
    return float((after - before).norm()) <= 1.0 + 1e-9


@safe
def warmup(m):
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    sched = m.make_schedule(opt, 4)
    rates = []
    for _ in range(6):
        rates.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return np.allclose(rates, [0.25, 0.5, 0.75, 1, 1, 1])


@safe
def best_state(m):
    model = torch.nn.Linear(1, 1, bias=False)
    trace = [3.0, 1.0, 2.0, 5.0]  # the weight after each epoch; the loss is the weight itself
    it = iter(trace)

    def train_epoch(mod):
        with torch.no_grad():
            mod.weight.fill_(next(it))

    out, best = m.train_keep_best(model, train_epoch, lambda mod: float(mod.weight), 4)
    return best == 1.0 and float(out.weight) == 1.0


@safe
def epoch_mean(m):
    x, y = linear_problem()
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1).double()
    batches = [(x[:12], y[:12]), (x[12:24], y[12:24]), (x[24:26], y[24:26])]
    with torch.no_grad():
        want = mse_fn(model(x[:26]), y[:26]).item()
    return math.isclose(m.dataset_loss(model, mse_fn, batches), want, rel_tol=1e-12)


@safe
def ema(m):
    torch.manual_seed(20)
    model = torch.nn.Linear(2, 1)
    avg = copy.deepcopy(model)
    start = avg.weight.detach().clone()
    with torch.no_grad():
        model.weight.add_(1.0)
    for _ in range(10):
        m.ema_update(avg, model, decay=0.9)
    want = model.weight + (start - model.weight) * 0.9 ** 10
    return torch.allclose(avg.weight, want)


# ---- data and leaks
@safe
def lm_pairs(m):
    ids = np.arange(100) * 7 % 31
    x, y = m.lm_pairs(ids, 8, [0, 5, 50])
    return all(np.array_equal(y[r], ids[s + 1:s + 9]) for r, s in enumerate([0, 5, 50]))


@safe
def shuffle(m):
    X = np.arange(20).reshape(10, 2)
    y = X[:, 0] * 10
    Xs, ys = m.shuffle(X, y, np.random.default_rng(21))
    return np.array_equal(ys, Xs[:, 0] * 10) and not np.array_equal(Xs, X)


@safe
def scaler(m):
    rng = np.random.default_rng(22)
    tr, te = rng.normal(size=(40, 3)), rng.normal(5, 2, size=(10, 3))
    a, _ = m.scale(tr, te)
    b, _ = m.scale(tr, te * 100)  # the test rows must not move the training rows
    return np.allclose(a, b) and np.allclose(a.mean(0), 0)


@safe
def dedup_split(m):
    rng = np.random.default_rng(23)
    texts = [f"t{int(i)}" for i in rng.integers(0, 60, 200)]
    train, test = m.split(texts, 0.2, np.random.default_rng(24))
    return not set(train) & set(test) and set(train) | set(test) == set(texts)


@safe
def cls_pad(m):
    ids, mask = m.collate([[101, 5, 6, 7], [101, 9]], 0)
    return bool((ids[:, 0] == 101).all()) and mask.sum().item() == 6


@safe
def label_map(m):
    tr, te = ["cat", "dog", "emu", "dog"], ["dog", "emu"]
    a, b = m.encode_splits(tr, te)
    return list(a) == [0, 1, 2, 1] and list(b) == [1, 2]


@safe
def val_aug(m):
    imgs = torch.randn(8, 1, 3, 3, generator=gen(25))
    g = gen(26)
    return torch.equal(m.transform(imgs, g, train=False), imgs) and \
        not torch.equal(m.transform(imgs, g, train=True), imgs)


@safe
def target_enc(m):
    rng = np.random.default_rng(27)
    cat, y = rng.integers(0, 50, 400), rng.integers(0, 2, 400).astype(float)  # labels are pure noise
    f = m.target_encode(cat, y)
    return abs(np.corrcoef(f, y)[0, 1]) < 0.15


@safe
def group_split(m):
    users = np.repeat(np.arange(30), 5)
    tr, te = m.split(users, 0.2, np.random.default_rng(28))
    return not set(users[tr]) & set(users[te]) and len(tr) + len(te) == 150


@safe
def rolling(m):
    v = np.random.default_rng(29).normal(size=40)
    f = m.rolling_mean_feature(v, 5)
    v2 = v.copy()
    v2[20] += 100.0  # day 20's own value must not reach day 20's feature
    return np.allclose(m.rolling_mean_feature(v2, 5)[:21], f[:21], equal_nan=True)


# ---- numerics
@safe
def log_softmax(m):
    logits, labels = torch.tensor([[0.0, 200.0], [1.0, 2.0]]), torch.tensor([0, 1])
    out = m.nll(logits, labels)
    return torch.isfinite(out) and torch.allclose(out, F.cross_entropy(logits, labels))


@safe
def uint8(m):
    a, b = np.array([10, 200], np.uint8), np.array([20, 100], np.uint8)
    return m.frame_change(a, b) == 55.0


@safe
def dist_grad(m):
    a = torch.zeros(3, 2, requires_grad=True)
    b = torch.tensor([[0.0, 0.0], [0.3, 0.4], [2.0, 0.0]])
    m.contrastive(a, b, torch.tensor([True, True, False])).backward()
    return bool(torch.isfinite(a.grad).all())


@safe
def fp16_softmax(m):
    x = torch.tensor([[12.0, 11.0, 0.0]], dtype=torch.float16)
    return torch.allclose(m.softmax_half(x).float(), torch.softmax(x.float(), -1), atol=1e-3)


@safe
def inplace(m):
    g = gen(30)
    x = torch.randn(4, 3, generator=g, dtype=torch.float64, requires_grad=True)
    w = torch.randn(3, 3, generator=g, dtype=torch.float64, requires_grad=True)
    return torch.autograd.gradcheck(m.gated, (x, w))


@safe
def const_col(m):
    X = np.column_stack([np.arange(5.0), np.full(5, 3.0)])
    with np.errstate(invalid="ignore", divide="ignore"):
        Z = m.standardise(X)
    return np.isfinite(Z).all() and np.allclose(Z[:, 1], 0)


@safe
def flat_index(m):
    rows, cols = np.array([60_000, 2], np.int32), np.array([7, 3], np.int32)
    with np.errstate(over="ignore"):
        out = m.flat_index(rows, cols, 40_000)
    return [int(v) for v in out] == [60_000 * 40_000 + 7, 80_003]


@safe
def variance(m):
    x = 10_000 + np.random.default_rng(31).normal(size=10_000)
    return abs(m.variance(x) - x.var()) < 0.01


@safe
def loss_scale(m):
    g = gen(32)
    x = torch.randn(64, 4, generator=g) * 1e-3
    w = torch.randn(4, 1, generator=g)
    y = x @ w + 1e-4
    # the reference is the exact gradient of the same float16 forward pass: loss scaling
    # repairs the backward pass's underflow, not the rounding of the forward one
    r16 = (x.half() @ w.half() - y.half()).double()
    ref = 2 / len(x) * x.half().double().T @ r16
    got = m.half_grads(w, x, y)
    return bool((got != 0).all()) and torch.allclose(got.double(), ref, rtol=0.01, atol=0)


@safe
def worker_rng(m):
    ds = m.Noisy(64, seed=33)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=2)
    draws = torch.cat(list(loader)).tolist()
    return len(set(draws)) == 64


@safe
def topk(m):
    g = gen(34)
    logits, labels = torch.randn(200, 10, generator=g), torch.randint(0, 10, (200,), generator=g)
    logits[torch.arange(200), labels] += 1.5  # a model with some skill
    want = np.mean([labels[i].item() in sorted(range(10), key=lambda c: -logits[i, c].item())[:3]
                    for i in range(200)])
    return math.isclose(m.top_k_accuracy(logits, labels, 3), want, rel_tol=1e-6)


# ---- test first (the property, metamorphic and differential tests live in test_solutions.py)
def dedupe_keeps_order(m, items):
    out = m.dedupe(items, key=lambda v: v)
    firsts = [v for i, v in enumerate(items) if v not in items[:i]]
    return out == firsts


def clip_box_ok(m):
    return m.clip_box((-3, 2, 15, 9), 10, 8) == (0, 2, 9, 7)


def stratify_ok(m, labels, rng):
    tr, te = m.stratified_split(labels, 0.25, rng)
    if set(tr) & set(te) or len(tr) + len(te) != len(labels):
        return False
    for c in np.unique(labels):
        n_c = int((labels == c).sum())
        if abs(int((labels[te] == c).sum()) - 0.25 * n_c) > 1:
            return False
    return True


def window_ref(x, w):
    return np.array([x[i:i + w].sum() for i in range(len(x) - w + 1)])
