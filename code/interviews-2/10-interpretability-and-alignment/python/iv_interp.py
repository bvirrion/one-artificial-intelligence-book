"""Exact mechanics behind the answers of Book 21, chapter 10: seeded synthetic activations with planted features
for probes (selectivity, confounds, capacity, difference of means against a whitened direction), a TopK sparse
autoencoder recovering planted features, the toy model of superposition, and the arithmetic of monitors and
control protocols (trusted monitoring, defer to trusted, upfront auditing, trajectory monitors)."""
import math

import numpy as np
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier


def tokens_with_types(n=6000, types=60, d=64, seed=0, signal=1.5):
    """Activations of n tokens of `types` token types: each type has its own embedding; a binary property is a
    planted linear direction added with strength `signal`; isotropic noise. Returns x, the property, the type ids."""
    rng = np.random.default_rng(seed)
    emb = rng.normal(0, 1, (types, d))
    t = rng.integers(0, types, n)
    y = rng.integers(0, 2, n)
    u = rng.normal(0, 1, d)
    u /= np.linalg.norm(u)
    x = emb[t] + signal * (2 * y - 1)[:, None] * u + rng.normal(0, 1, (n, d))
    return x, y, t


def selectivity_study(seed=0):
    """Linear and MLP probes on the property and on a control task (a random label per token type). Test accuracy."""
    x, y, t = tokens_with_types(seed=seed)
    control = np.random.default_rng(seed + 1).integers(0, 2, t.max() + 1)[t]
    half = len(x) // 2
    out = {}
    for name, make in (("linear", lambda: LogisticRegression(max_iter=2000)),
                       ("mlp", lambda: MLPClassifier((256,), max_iter=600, random_state=seed))):
        acc = []
        for target in (y, control):
            m = make().fit(x[:half], target[:half])
            acc.append(float(m.score(x[half:], target[half:])))
        out[name] = tuple(acc)
    return out


def confound_probe(n=4000, d=64, seed=0, corr_train=0.9):
    """A property with a weak direction and a confound (say, length) with a strong one. In training data the two agree
    in a share `corr_train` of examples; at test they are independent. Returns train and test accuracy for the
    property, and the cosines of the probe's direction with both planted directions."""
    rng = np.random.default_rng(seed)
    q = np.linalg.qr(rng.normal(0, 1, (d, 2)))[0]
    p_dir, c_dir = q[:, 0], q[:, 1]

    def draw(m, agree):
        y = rng.integers(0, 2, m)
        c = np.where(rng.random(m) < agree, y, 1 - y)
        x = 0.5 * (2 * y - 1)[:, None] * p_dir + 2.0 * (2 * c - 1)[:, None] * c_dir + rng.normal(0, 1, (m, d))
        return x, y

    xtr, ytr = draw(n, corr_train)
    xte, yte = draw(n, 0.5)
    m = LogisticRegression(max_iter=2000).fit(xtr, ytr)
    w = m.coef_[0] / np.linalg.norm(m.coef_[0])
    return float(m.score(xtr, ytr)), float(m.score(xte, yte)), float(w @ p_dir), float(w @ c_dir)


def capacity_probe(n=2000, d=4096, seed=0):
    """Random labels on random activations with n < d: an almost unregularised linear probe fits the training set
    and is at chance on held-out data."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (2 * n, d))
    y = rng.integers(0, 2, 2 * n)
    m = LogisticRegression(C=1e4, max_iter=5000).fit(x[:n], y[:n])
    return float(m.score(x[:n], y[:n])), float(m.score(x[n:], y[n:]))


def diff_means_vs_whitened(n=4000, d=32, seed=0):
    """Two classes whose means differ along one axis, with noise strongly correlated across that axis and another.
    Accuracy of the difference-of-means direction and of the whitened (LDA) direction, thresholded at the midpoint."""
    rng = np.random.default_rng(seed)
    cov = np.eye(d)
    cov[0, 0], cov[1, 1], cov[0, 1], cov[1, 0] = 4.0, 4.0, 3.8, 3.8
    chol = np.linalg.cholesky(cov)
    y = rng.integers(0, 2, n)
    mu = np.zeros(d)
    mu[0] = 1.0
    x = (2 * y - 1)[:, None] * mu + rng.normal(0, 1, (n, d)) @ chol.T
    half = n // 2
    a, b = x[:half][y[:half] == 1], x[:half][y[:half] == 0]
    dm = a.mean(0) - b.mean(0)
    sw = np.cov(np.vstack([a - a.mean(0), b - b.mean(0)]).T)
    lda = np.linalg.solve(sw, dm)
    mid = (a.mean(0) + b.mean(0)) / 2

    def acc(w):
        return float((((x[half:] - mid) @ w > 0) == (y[half:] == 1)).mean())

    cos = float(dm @ lda / np.linalg.norm(dm) / np.linalg.norm(lda))
    return acc(dm), acc(lda), cos


def planted_features(n=20_000, features=64, d=32, active=0.04, seed=0):
    g = torch.Generator().manual_seed(seed)
    atoms = torch.randn(features, d, generator=g)
    atoms = atoms / atoms.norm(dim=1, keepdim=True)
    on = torch.rand(n, features, generator=g) < active
    mag = torch.rand(n, features, generator=g) + 0.5
    codes = on * mag
    return codes @ atoms, atoms


def topk_sae(x, latents, k, steps=3000, lr=1e-3, seed=0):
    """A TopK sparse autoencoder trained with Adam on x, its encoder initialised to the transpose of its unit-norm
    decoder and its bias to the data mean. Returns the dictionary (unit-norm decoder rows), the share of variance
    explained, and the share of latents that never fire on the data."""
    torch.manual_seed(seed)
    d = x.shape[1]
    dec = torch.nn.Parameter(torch.randn(latents, d) / math.sqrt(d))
    enc = torch.nn.Linear(d, latents)
    with torch.no_grad():
        enc.weight.copy_(dec / dec.norm(dim=1, keepdim=True))
        enc.bias.zero_()
    b = torch.nn.Parameter(x.mean(0).clone())
    opt = torch.optim.Adam([*enc.parameters(), dec, b], lr=lr)

    def code(z):
        pre = torch.relu(enc(z - b))
        top = pre.topk(k, dim=1)
        return torch.zeros_like(pre).scatter(1, top.indices, top.values)

    g = torch.Generator().manual_seed(seed + 1)
    for _ in range(steps):
        batch = x[torch.randint(0, len(x), (512,), generator=g)]
        w = dec / dec.norm(dim=1, keepdim=True)
        loss = ((code(batch) @ w + b - batch) ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        w = dec / dec.norm(dim=1, keepdim=True)
        c = code(x)
        ev = 1 - float(((c @ w + b - x) ** 2).sum() / ((x - x.mean(0)) ** 2).sum())
        dead = float(((c > 0).sum(0) == 0).float().mean())
    return w.detach(), ev, dead


def recovery(atoms, dictionary, threshold=0.9):
    """Share of planted atoms whose best dictionary row has cosine above `threshold`, and the mean best cosine."""
    best = (atoms @ dictionary.T).max(1).values
    return float((best > threshold).float().mean()), float(best.mean())


def sae_study(seed=0, k=3):
    """Dictionaries of 32, 64 and 128 latents on 64 planted features: recovery share, mean best cosine, variance
    explained, dead share."""
    x, atoms = planted_features(seed=seed)
    out = {}
    for latents in (32, 64, 128):
        w, ev, dead = topk_sae(x, latents, k=k, seed=seed)
        out[latents] = (*recovery(atoms, w), ev, dead)
    return out


def active_count(n=20_000, features=64, active=0.04, seed=0):
    """Share of planted-feature examples with more than 3 active features."""
    g = torch.Generator().manual_seed(seed)
    torch.randn(features, 32, generator=g)
    on = torch.rand(n, features, generator=g) < active
    return float((on.sum(1) > 3).float().mean())


def toy_superposition(n=20, m=5, sparsity=0.0, steps=3000, seed=0, batch=1024):
    """The toy model of superposition: x of n features with importance 0.9^i, each zero with probability `sparsity`,
    otherwise uniform on [0, 1]; reconstruct by ReLU(W^T W x + b) with W of shape m x n. Returns the number of
    features whose column of W has norm above 0.5, and the largest |cosine| between two such columns."""
    torch.manual_seed(seed)
    w = torch.nn.Parameter(torch.randn(m, n) * 0.1)
    b = torch.nn.Parameter(torch.zeros(n))
    imp = 0.9 ** torch.arange(n, dtype=torch.float32)
    opt = torch.optim.Adam([w, b], lr=1e-2)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x = torch.rand(batch, n, generator=g) * (torch.rand(batch, n, generator=g) >= sparsity)
        out = torch.relu(x @ w.T @ w + b)
        loss = (imp * (out - x) ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        norms = w.norm(dim=0)
        kept = norms > 0.5
        cols = w[:, kept] / norms[kept]
        gram = (cols.T @ cols).abs() - torch.eye(int(kept.sum()))
        return int(kept.sum()), float(gram.max()) if int(kept.sum()) > 1 else 0.0


def trusted_monitoring(dprime, audit=0.01, defer=0.0):
    """Benign suspicion scores N(0, 1), attack scores N(d', 1). Audit the top `audit` share of benign-calibrated
    scores; defer the next `defer` share to the trusted model. Returns the shares of attacks audited and deferred."""
    t_audit = stats.norm.isf(audit)
    t_defer = stats.norm.isf(audit + defer)
    caught = float(stats.norm.sf(t_audit - dprime))
    deferred = float(stats.norm.sf(t_defer - dprime)) - caught
    return caught, deferred


def upfront_auditing(tasks=10_000, audited=200, grid=None):
    """Every task in the first `audited` is fully audited; the attacker attacks each task with probability q and wins
    with its first attack after the audited window if none fell inside it. Best q and the attacker's win chance."""
    qs = np.geomspace(1e-5, 1e-1, 4001) if grid is None else np.asarray(grid)
    win = (1 - qs) ** audited * (1 - (1 - qs) ** (tasks - audited))
    i = int(win.argmax())
    return float(qs[i]), float(win[i])


def trajectory_catch(per_step=0.8, steps=5, fpr=0.01):
    """Each step of an attack shifts a step's suspicion by d' = per_step. A monitor of the summed score sees
    d' = per_step * sqrt(steps); a per-step monitor with the same total false-positive rate flags any step above the
    per-step threshold. Catch rates of both at the given false-positive rate per trajectory."""
    t_sum = stats.norm.isf(fpr)
    summed = float(stats.norm.sf(t_sum - per_step * math.sqrt(steps)))
    per = 1 - (1 - fpr) ** (1 / steps)
    t_step = stats.norm.isf(per)
    any_step = float(1 - stats.norm.cdf(t_step - per_step) ** steps)
    return summed, any_step


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half
