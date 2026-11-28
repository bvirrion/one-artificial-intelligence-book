"""Book 22, chapter 6: the symptom each stem reports, measured on the bug_ module (numbers rounded in the stem)."""

import copy

import dbg_checks as checks
import numpy as np
import torch
import torch.nn.functional as F
from dbg_checks import Net, gen, linear_problem, mse_fn, qkv, tiny_gpt


def eye_v(T, B=2):
    return torch.eye(T).expand(B, T, T)


def mse_shape(m, f):
    torch.manual_seed(1)
    model, x, y = torch.nn.Linear(3, 1), torch.randn(8, 3), torch.randn(8)
    return round(m.mse(model, x, y).item(), 3), round(f.mse(model, x, y).item(), 3)


def softmax_axis(m, f):
    z = np.random.default_rng(2).normal(size=(4, 5)) * 3
    return [round(float(s), 3) for s in m.softmax(z).sum(1)]


def standardise(m, f):
    X = np.random.default_rng(3).normal([5, -2, 100], [1, 3, 10], size=(50, 3))
    Z = m.standardise(X)
    return [round(float(v), 2) for v in Z.mean(0)], [round(float(v), 2) for v in Z.std(0)]


def accuracy(m, f):
    logits = torch.tensor([[2.0, 1, 0], [0, 3, 1], [1, 0, 4], [5, 0, 0]])
    return m.accuracy(logits, torch.tensor([[0], [1], [0], [0]]))


def channel_bias(m, f):
    out = m.add_channel_bias(torch.zeros(2, 3, 4, 3), torch.tensor([1.0, 2.0, 3.0]))
    return out[0, 1, 0].tolist()


def causal_mask(m, f):
    q, k, v = qkv(8)
    out = m.causal_attention(q, k, v)
    return int(torch.isnan(out).any(-1).sum()), int(out.shape[0] * out.shape[1])


def attn_scale(m, f):
    q, k, v = qkv(9)
    ref = F.scaled_dot_product_attention(q, k, v)
    return round(float((m.attention(q, k, v) - ref).abs().max()), 2)


def zero_grad(m, f):
    x, y = linear_problem()
    out = []
    for mod in (m, f):
        torch.manual_seed(0)
        model = torch.nn.Linear(3, 1).double()
        mod.train(model, x, y, 20, 0.1)
        out.append(round(mse_fn(model(x), y).item(), 3))
    return out


def eval_mode(m, f):
    x, y = linear_problem()
    model = checks.Spy()
    m.fit(model, [(x[:16], y[:16]), (x[16:], y[16:])], (x, y), 3, 0.05)
    return model.modes


def detached(m, f):
    x, y = linear_problem()
    out = []
    for mod in (m, f):
        torch.manual_seed(0)
        model = torch.nn.Linear(3, 1).double()
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        out.append([round(mod.train_step(model, opt, x, y, 1e-3), 3) for _ in range(200)][-1])
    return out


def accumulate(m, f):
    x, y = linear_problem()
    norms = []
    for mod in (m, f):
        torch.manual_seed(0)
        model = torch.nn.Linear(3, 1).double()
        mod.accumulate(model, mse_fn, [(x[i:i + 8], y[i:i + 8]) for i in range(0, 32, 8)])
        norms.append(torch.cat([p.grad.flatten() for p in model.parameters()]).norm())
    return round(float(norms[0] / norms[1]), 6)


def lm_pairs(m, f):
    ids = np.arange(100) * 7 % 31
    x, y = m.lm_pairs(ids, 8, [0, 5, 50])
    return int((x == y).sum()), x.size


def shuffle(m, f):
    X = np.arange(20).reshape(10, 2)
    Xs, ys = m.shuffle(X, X[:, 0] * 10, np.random.default_rng(21))
    return int((ys == Xs[:, 0] * 10).sum())


def log_softmax(m, f):
    logits, labels = torch.tensor([[0.0, 200.0], [1.0, 2.0]]), torch.tensor([0, 1])
    return m.nll(logits, labels).item(), round(f.nll(logits, labels).item(), 3)


def uint8(m, f):
    return m.frame_change(np.array([10, 200], np.uint8), np.array([20, 100], np.uint8))


def merge_heads(m, f):
    torch.manual_seed(4)
    out = torch.randn(2, 3, 5, 4)
    return round(float((m.merge_heads(out) - f.merge_heads(out)).abs().max()), 2)


def lm_loss(m, f):
    torch.manual_seed(5)
    logits, targets = torch.randn(3, 3, 7), torch.randint(0, 7, (3, 3))
    return round(m.lm_loss(logits, targets).item(), 3), round(f.lm_loss(logits, targets).item(), 3)


def pair_features(m, f):
    u, i = torch.arange(6.0).view(3, 2), 100 + torch.arange(6.0).view(3, 2)
    return m.pair_features(u, i)[0].tolist()


def stable_softmax(m, f):
    x = torch.randn(4, 4, generator=gen(6)) * 5
    return round(float((m.stable_softmax(x) - torch.softmax(x, -1)).abs().max()), 2)


def cosine(m, f):
    return [round(float(v), 2) for v in np.diag(m.cosine_matrix(np.random.default_rng(7).normal(size=(5, 3))))]


def mask_after(m, f):
    q, k, _ = qkv(8)
    w = m.causal_attention(q, k, eye_v(6))
    return [round(float(s), 2) for s in w[0].sum(-1)]


def bool_mask(m, f):
    q, k, _ = qkv(8)
    w = m.causal_attention(q, k, eye_v(6))
    return round(float(torch.triu(w[0], 1).sum(-1)[0]), 2)


def residual(m, f):
    model = tiny_gpt(10)
    x = torch.randn(2, 5, 32, generator=gen(10), dtype=torch.float64)
    b = model.blocks[0]
    return round(float((m.block_forward(b, x) - b(x)).abs().max()), 2)


def norm_place(m, f):
    model = tiny_gpt(10)
    x = 3 * torch.randn(2, 5, 32, generator=gen(10), dtype=torch.float64)
    b = model.blocks[0]
    return round(float(m.block_forward(b, x).std(-1).mean()), 2), round(float(b(x).std(-1).mean()), 2)


def final_norm(m, f):
    model = tiny_gpt(11)
    ids = torch.randint(0, 30, (2, 7), generator=gen(11))
    return round(float((m.logits(model, ids) - model(ids)).abs().max()), 2)


def query_axis(m, f):
    q, k, _ = qkv(12, T=5)
    w = m.attention(q, k, eye_v(5))
    return [round(float(s), 2) for s in w[0].sum(-1)]


def sched_rate(m, f):
    x, y = linear_problem()
    model = torch.nn.Linear(3, 1).double()
    return [round(v, 5) for v in m.train(model, [(x[:16], y[:16]), (x[16:], y[16:])], 4, 0.1, 0.5)]


def new_head(m, f):
    torch.manual_seed(18)
    model = Net()
    x, y = torch.randn(16, 4), torch.randint(0, 5, (16,))
    torch.manual_seed(19)
    out = m.finetune(model, 5, [(x, y)] * 3, 1e-2)
    torch.manual_seed(19)
    return float((out.head.weight - torch.nn.Linear(8, 5).weight).abs().max())


def running_loss(m, f):
    x, y = linear_problem()
    model = torch.nn.Linear(3, 1).double()
    out = m.epoch(model, torch.optim.SGD(model.parameters(), lr=0.01), mse_fn, [(x[:16], y[:16])])
    return type(out).__name__, out.grad_fn is not None


def clip(m, f):
    x, y = linear_problem()
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1).double()
    before = torch.cat([p.detach().flatten() for p in model.parameters()])
    m.step(model, torch.optim.SGD(model.parameters(), lr=1.0), mse_fn, x, 100 * y, max_norm=1.0)
    return round(float((torch.cat([p.detach().flatten() for p in model.parameters()]) - before).norm()), 1)


def warmup(m, f):
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    sched, rates = m.make_schedule(opt, 4), []
    for _ in range(6):
        rates.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return rates


def scaler(m, f):
    rng = np.random.default_rng(22)
    tr, te = rng.normal(size=(40, 3)), rng.normal(5, 2, size=(10, 3))
    return [round(float(v), 2) for v in m.scale(tr, te)[0].mean(0)]


def dedup_split(m, f):
    rng = np.random.default_rng(23)
    texts = [f"t{int(i)}" for i in rng.integers(0, 60, 200)]
    train, test = m.split(texts, 0.2, np.random.default_rng(24))
    return len(set(train) & set(test)), len(set(test))


def cls_pad(m, f):
    return m.collate([[101, 5, 6, 7], [101, 9]], 0)[0][:, 0].tolist()


def label_map(m, f):
    return [list(map(int, a)) for a in m.encode_splits(["cat", "dog", "emu", "dog"], ["dog", "emu"])]


def val_aug(m, f):
    imgs = torch.randn(8, 1, 3, 3, generator=gen(25))
    g = gen(26)
    a, b = m.transform(imgs, g, train=False), m.transform(imgs, g, train=False)
    return int((a != b).flatten(1).any(1).sum())


def dist_grad(m, f):
    a = torch.zeros(3, 2, requires_grad=True)
    b = torch.tensor([[0.0, 0.0], [0.3, 0.4], [2.0, 0.0]])
    m.contrastive(a, b, torch.tensor([True, True, False])).backward()
    return int(torch.isnan(a.grad).any(1).sum())


def fp16_softmax(m, f):
    out = m.softmax_half(torch.tensor([[12.0, 11.0, 0.0]], dtype=torch.float16))
    return float(torch.exp(torch.tensor(12.0, dtype=torch.float16))), int(torch.isnan(out).sum())


def inplace(m, f):
    x = torch.randn(4, 3, requires_grad=True)
    try:
        m.gated(x, torch.randn(3, 3)).sum().backward()
    except RuntimeError as e:
        return "modified by an inplace operation" in str(e)
    return False


def const_col(m, f):
    with np.errstate(invalid="ignore", divide="ignore"):
        Z = m.standardise(np.column_stack([np.arange(5.0), np.full(5, 3.0)]))
    return int(np.isnan(Z).sum())


def pad_mask(m, f):
    q, k, v = qkv(13, B=2, T=5)
    real = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
    alone = F.scaled_dot_product_attention(q[1:, :3], k[1:, :3], v[1:, :3])
    return round(float((m.attention(q, k, v, real)[1, :3] - alone[0]).abs().max()), 2)


def rope_values(m, f):
    g = gen(14)
    q, k, v = (torch.randn(6, 8, generator=g, dtype=torch.float64) for _ in range(3))
    pos = torch.arange(6)
    return round(float((m.attend(q, k, v, pos) - m.attend(q, k, v, pos + 10)).abs().max()), 2)


def layernorm(m, f):
    x = torch.randn(3, 4, 8, generator=gen(15), dtype=torch.float64)
    ln = torch.nn.LayerNorm(8).double()
    return round(float((m.layer_norm(x, ln.weight, ln.bias) - ln(x)).abs().max()), 3)


def head_scale(m, f):
    q, k, v = qkv(16, T=5, d=12)
    return round(float((m.multi_head(q, k, v, 3) - f.multi_head(q, k, v, 3)).abs().max()), 2)


def best_state(m, f):
    model = torch.nn.Linear(1, 1, bias=False)
    it = iter([3.0, 1.0, 2.0, 5.0])

    def train_epoch(mod):
        with torch.no_grad():
            mod.weight.fill_(next(it))
    out, best = m.train_keep_best(model, train_epoch, lambda mod: float(mod.weight), 4)
    return best, float(out.weight)


def epoch_mean(m, f):
    x, y = linear_problem()
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1).double()
    batches = [(x[:12], y[:12]), (x[12:24], y[12:24]), (x[24:26], y[24:26])]
    return round(m.dataset_loss(model, mse_fn, batches), 3), round(f.dataset_loss(model, mse_fn, batches), 3)


def ema(m, f):
    torch.manual_seed(20)
    model = torch.nn.Linear(2, 1)
    avg = copy.deepcopy(model)
    with torch.no_grad():
        model.weight.add_(1.0)
    m.ema_update(avg, model, decay=0.999)
    return round(float((avg.weight - model.weight).abs().max()), 4)


def target_enc(m, f):
    rng = np.random.default_rng(27)
    cat, y = rng.integers(0, 50, 400), rng.integers(0, 2, 400).astype(float)
    return round(float(np.corrcoef(m.target_encode(cat, y), y)[0, 1]), 2), \
        round(float(np.corrcoef(f.target_encode(cat, y), y)[0, 1]), 2)


def group_split(m, f):
    users = np.repeat(np.arange(30), 5)
    tr, te = m.split(users, 0.2, np.random.default_rng(28))
    return len(set(users[tr]) & set(users[te])), len(set(users[te]))


def rolling(m, f):
    v = np.random.default_rng(29).normal(size=40)
    v2 = v.copy()
    v2[20] += 100.0
    return round(float(m.rolling_mean_feature(v2, 5)[20] - m.rolling_mean_feature(v, 5)[20]), 2)


def flat_index(m, f):
    with np.errstate(over="ignore"):
        return int(m.flat_index(np.array([60_000], np.int32), np.array([7], np.int32), 40_000)[0])


def worker_rng(m, f):
    loader = torch.utils.data.DataLoader(m.Noisy(64, seed=33), batch_size=8, num_workers=2)
    return len(set(torch.cat(list(loader)).tolist()))


def variance(m, f):
    x = 10_000 + np.random.default_rng(31).normal(size=10_000)
    return round(m.variance(x), 2), round(float(x.var()), 3)


def loss_scale(m, f):
    g = gen(32)
    x = torch.randn(64, 4, generator=g) * 1e-3
    w = torch.randn(4, 1, generator=g)
    return int((m.half_grads(w, x, x @ w + 1e-4) == 0).sum())


def topk(m, f):
    g = gen(34)
    logits, labels = torch.randn(200, 10, generator=g), torch.randint(0, 10, (200,), generator=g)
    logits[torch.arange(200), labels] += 1.5
    return round(m.top_k_accuracy(logits, labels, 3), 3), round(f.top_k_accuracy(logits, labels, 3), 3)
