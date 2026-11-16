"""Every number printed in the answers to Book 20, chapter 11 (Unsupervised Learning): exact passes, then simulations."""

import itertools
import math

import numpy as np
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import make_circles
from sklearn.metrics import adjusted_rand_score

NONNUMERIC = {}


def lloyd(x, centres, steps=20):
    c = np.array(centres, float)
    hist = [c.copy()]
    for _ in range(steps):
        lab = np.argmin(np.abs(x[:, None] - c[None, :]), 1)
        new = np.array([x[lab == j].mean() if (lab == j).any() else c[j] for j in range(c.size)])
        if np.allclose(new, c):
            break
        c = new
        hist.append(c.copy())
    lab = np.argmin(np.abs(x[:, None] - c[None, :]), 1)
    return c, lab, ((x - c[lab]) ** 2).sum(), hist


def test_q1():
    x = np.array([1, 2, 3, 10, 11, 12.0])
    c, lab, sse, hist = lloyd(x, [1, 2])
    assert np.allclose(hist[1], [1, 7.6]) and np.allclose(c, [2, 11]) and sse == 4
    assert math.isclose(((x[1:] - 7.6) ** 2).sum(), 89.2)


def test_q2():
    ev = np.array([6, 3, 1.0])
    assert ev[0] / ev.sum() == 0.6 and ev[:2].sum() / ev.sum() == 0.9 and ev[1:].sum() == 4
    r = np.random.default_rng(0)
    q, _ = np.linalg.qr(r.standard_normal((3, 3)))
    x = r.standard_normal((200_000, 3)) * np.sqrt(ev) @ q.T
    u = np.linalg.eigh(np.cov(x, rowvar=False))[1][:, -1:]
    rec = x @ u @ u.T
    assert abs(((x - rec) ** 2).sum(1).mean() - 4) < 0.05


def test_q3():
    w, v = np.linalg.eigh(np.array([[1, 0.8], [0.8, 1]]))
    assert np.allclose(w, [0.2, 1.8]) and np.allclose(np.abs(v[:, 1]), [1 / math.sqrt(2)] * 2)
    assert math.isclose(1.8 / 2, 0.9)
    w2, v2 = np.linalg.eigh(np.array([[1, -0.8], [-0.8, 1]]))
    assert np.allclose(w2, [0.2, 1.8]) and np.isclose(v2[0, 1] * v2[1, 1], -0.5)


def test_q4():
    r = stats.norm.pdf(1) / (stats.norm.pdf(1) + stats.norm.pdf(1, 4))
    assert math.isclose(r, 1 / (1 + math.exp(-4))) and round(r, 3) == 0.982


def test_q5():
    assert 2**5 - 1 == 31 and 1 + 4 * 2 == 9 and 4 + 2**4 == 20


def test_q6():
    assert math.isclose(1 / 15 - 1 / 36, 7 / 180)
    rel = math.sqrt(1000 * 7 / 180) / (1000 / 6)
    assert round(rel, 3) == 0.037 and round(math.sqrt(1000 * 7 / 180), 2) == 6.24
    r = np.random.default_rng(1)
    a, b = r.random((2000, 1000)), r.random((2000, 1000))
    d2 = ((a - b) ** 2).sum(1)
    assert abs(d2.mean() - 1000 / 6) < 0.5 and abs(d2.std() / d2.mean() - rel) < 0.003
    d = np.sqrt(d2)
    assert round(d.std() / d.mean(), 3) == 0.019
    assert round(math.sqrt(10 * 7 / 180) / (10 / 6), 2) == 0.37


def test_q7():
    x, y = make_circles(1000, factor=0.4, noise=0.03, random_state=0)
    km = adjusted_rand_score(y, KMeans(2, n_init=10, random_state=0).fit_predict(x))
    sl = adjusted_rand_score(y, AgglomerativeClustering(2, linkage="single").fit_predict(x))
    assert round(km, 3) == -0.001 and sl == 1.0
    radius = np.linalg.norm(x, axis=1)[:, None]
    assert adjusted_rand_score(y, KMeans(2, n_init=10, random_state=0).fit_predict(radius)) == 1.0


def best_sse(x, k):
    x = np.sort(x)
    best = math.inf
    for cuts in itertools.combinations(range(1, x.size), k - 1):
        parts = np.split(x, cuts)
        best = min(best, sum(((p - p.mean()) ** 2).sum() for p in parts))
    return best


def test_q8():
    x = np.array([0, 1, 10, 11, 20, 21.0])
    c, _, sse, _ = lloyd(x, [0, 1, 15])
    assert np.allclose(c, [0, 1, 15.5]) and sse == 101
    assert [best_sse(x, k) for k in range(1, 5)] == [401.5, 101.5, 1.5, 1.0]
    a = ((x[:2] - 0.5) ** 2).sum() + ((x[2:] - 15.5) ** 2).sum()
    b = ((x[:4] - 5.5) ** 2).sum() + ((x[4:] - 20.5) ** 2).sum()
    assert a == b == 101.5


def test_q9():
    r = np.random.default_rng(2)
    a = r.standard_normal((5, 5))
    cov = a @ a.T
    ev, vec = np.linalg.eigh(cov)
    top = vec[:, -2:]
    err_pca = np.trace(cov) - np.trace(top.T @ cov @ top)
    assert math.isclose(err_pca, ev[:3].sum())
    for _ in range(500):
        p, _ = np.linalg.qr(r.standard_normal((5, 2)))
        assert np.trace(cov) - np.trace(p.T @ cov @ p) >= err_pca - 1e-9


A = np.array([[0.7, 0.3], [0.4, 0.6]])
EMIT = {"H": np.array([0.9, 0.2]), "T": np.array([0.1, 0.8])}
PI = np.array([0.5, 0.5])


def test_q10():
    a1 = PI * EMIT["H"]
    a2 = (a1 @ A) * EMIT["T"]
    assert np.allclose(a1, [0.45, 0.1]) and np.allclose(a2, [0.0355, 0.156]) and math.isclose(a2.sum(), 0.1915)
    total = sum(PI[s] * EMIT["H"][s] * A[s, t] * EMIT["T"][t] for s in range(2) for t in range(2))
    assert math.isclose(total, 0.1915)
    paths = sorted(PI[s] * EMIT["H"][s] * A[s, t] * EMIT["T"][t] for s in range(2) for t in range(2))
    assert np.allclose(paths, [0.004, 0.0315, 0.048, 0.108])


def test_q11():
    x = np.array([-1, 0, 4, 5.0])

    def ll(mu, w):
        return np.log((w * stats.norm.pdf(x[:, None], mu, 1)).sum(1)).sum()

    mu, w = np.array([0.0, 1.0]), np.array([0.5, 0.5])
    resp = w * stats.norm.pdf(x[:, None], mu, 1)
    resp /= resp.sum(1, keepdims=True)
    assert np.allclose(resp[:, 0].round(3), [0.818, 0.622, 0.029, 0.011])
    mu2 = (resp * x[:, None]).sum(0) / resp.sum(0)
    w2 = resp.mean(0)
    assert np.allclose(mu2.round(3), [-0.436, 3.431]) and np.allclose(w2.round(3), [0.370, 0.630])
    assert round(ll(mu, w), 2) == -18.73 and round(ll(mu2, w2), 2) == -8.23
    assert round(resp[:, 0].sum(), 2) == 1.48
    for _ in range(200):
        resp = w2 * stats.norm.pdf(x[:, None], mu2, 1)
        resp /= resp.sum(1, keepdims=True)
        mu2, w2 = (resp * x[:, None]).sum(0) / resp.sum(0), resp.mean(0)
    assert np.allclose(mu2, [-0.5, 4.5], atol=0.01) and np.allclose(w2, [0.5, 0.5], atol=0.01)


def test_q12():
    d1 = PI * EMIT["H"]
    d2 = np.max(d1[:, None] * A, 0) * EMIT["T"]
    assert np.allclose(d2, [0.0315, 0.108]) and round(d2.max() / 0.1915, 2) == 0.56
    b1 = A @ EMIT["T"]
    assert np.allclose(b1, [0.31, 0.52])
    post1 = d1 * b1 / 0.1915
    assert round(post1[0], 3) == 0.728
    a2 = (d1 @ A) * EMIT["T"]
    assert round(a2[1] / a2.sum(), 3) == 0.815


def test_q13():
    p11 = 0.5 * 0.9 * 0.8 + 0.5 * 0.1 * 0.2
    assert math.isclose(p11, 0.37) and math.isclose((p11 - 0.25) / 0.25, 0.48) and math.isclose(0.8 * 0.6, 0.48)
    r = np.random.default_rng(3)
    a = r.integers(0, 2, 400_000)
    b = a ^ (r.random(a.size) < 0.1)
    c = a ^ (r.random(a.size) < 0.2)
    assert abs(np.corrcoef(b, c)[0, 1] - 0.48) < 0.005
    assert abs(np.corrcoef(b[a == 1], c[a == 1])[0, 1]) < 0.01


def test_q14():
    for s, expect in ((1.0, 0.599), (0.1, 1.0)):
        lo = (16 - 8 * 1.9) / (2 * s * s)
        assert round(1 / (1 + math.exp(-lo)), 3) == expect
    assert math.exp(-40) < 5e-18


def pc_angle(var, seed, n=1000, reps=500):
    r = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        x = r.standard_normal((n, 2)) * np.sqrt(var)
        u = np.linalg.eigh(np.cov(x, rowvar=False))[1][:, -1]
        out.append(math.degrees(math.atan2(abs(u[1]), abs(u[0]))))
    return np.median(out)


def test_q15():
    assert round(pc_angle([1.01, 1.0], 0)) in (37, 38, 39)
    assert round(pc_angle([2.0, 1.0], 1), 1) in (1.6, 1.7, 1.8)
    rms = math.degrees(math.sqrt(2 / 1000))
    assert round(math.sqrt(2 / 1000), 3) == 0.045 and round(rms, 1) == 2.6
    assert round(stats.norm.ppf(0.75), 2) == 0.67 and round(stats.norm.ppf(0.75) * rms, 1) == 1.7


def test_q16():
    r = np.random.default_rng(4)
    tops, shares, ranks = [], [], []
    for _ in range(20):
        z = r.standard_normal((50, 1000))
        s = np.linalg.svd(z - z.mean(0), compute_uv=False) ** 2 / 49
        tops.append(s[0])
        shares.append(s[0] / s.sum())
        ranks.append((s > 1e-8).sum())
    assert set(ranks) == {49} and round((1 + math.sqrt(20)) ** 2, 1) == 29.9
    assert abs(np.mean(tops) - 29.9) < 1.5 and round(np.mean(shares), 2) == 0.03


def test_q17():
    k, d, n = 3, 10, 500
    full = (k - 1) + k * d + k * d * (d + 1) // 2
    diag = (k - 1) + k * d + k * d
    assert full == 197 and diag == 62 and round((full - diag) * math.log(n)) == 839
    assert (k - 1) + k * d + d * (d + 1) // 2 == 87
    from sklearn.mixture import GaussianMixture  # noqa: PLC0415
    x = np.random.default_rng(5).standard_normal((n, d))
    g = GaussianMixture(3, covariance_type="full", random_state=0).fit(x)
    assert g._n_parameters() == 197


def test_q18():
    n = 10**6
    assert round(n * (n - 1) / 2 * 8 / 1e12, 1) == 4.0 and round(n * (n - 1) / 2 * 4 / 1e12, 1) == 2.0
    from scipy.cluster.hierarchy import fcluster, linkage  # noqa: PLC0415
    from scipy.sparse.csgraph import minimum_spanning_tree  # noqa: PLC0415
    from scipy.spatial.distance import pdist, squareform  # noqa: PLC0415
    r = np.random.default_rng(6)
    x = np.r_[r.normal(0, 0.3, (40, 2)), r.normal(5, 0.3, (40, 2)), r.normal([0, 5], 0.3, (40, 2))]
    lab = fcluster(linkage(x, "single"), 3, "maxclust")
    mst = minimum_spanning_tree(squareform(pdist(x))).toarray()
    edges = np.argwhere(mst > 0)
    keep = np.sort(mst[mst > 0])[:-2]
    adj = np.zeros_like(mst, bool)
    for i, j in edges:
        if mst[i, j] <= keep.max():
            adj[i, j] = adj[j, i] = True
    from scipy.sparse.csgraph import connected_components  # noqa: PLC0415
    _, comp = connected_components(adj)
    assert adjusted_rand_score(lab, comp) == 1.0


def test_q19():
    cov = np.eye(4)
    cov[0, 1] = cov[1, 0] = 1
    w, v = np.linalg.eigh(cov)
    assert np.allclose(sorted(w), [0, 1, 1, 2]) and w.max() / w.sum() == 0.5
    assert np.allclose(np.abs(v[:, -1]), [1 / math.sqrt(2), 1 / math.sqrt(2), 0, 0])


def dp_kmeans(x, k):
    x = np.sort(np.asarray(x, float))
    n = x.size
    s1, s2 = np.r_[0, np.cumsum(x)], np.r_[0, np.cumsum(x * x)]

    def cost(i, j):  # points i..j-1
        m = j - i
        return s2[j] - s2[i] - (s1[j] - s1[i]) ** 2 / m

    d = np.full((n + 1, k + 1), math.inf)
    arg = np.zeros((n + 1, k + 1), int)
    d[0, 0] = 0
    for m in range(1, k + 1):
        for j in range(1, n + 1):
            for i in range(m - 1, j):
                v = d[i, m - 1] + cost(i, j)
                if v < d[j, m]:
                    d[j, m], arg[j, m] = v, i
    cuts, j = [], n
    for m in range(k, 0, -1):
        cuts.append(arg[j, m])
        j = arg[j, m]
    return d[n, k], sorted(cuts)[1:]


def test_q20():
    x = [0, 1, 10, 11, 20, 21]
    val, cuts = dp_kmeans(x, 3)
    assert math.isclose(val, 1.5) and cuts == [2, 4]
    r = np.random.default_rng(7)
    for _ in range(20):
        pts = r.normal(0, 5, 9)
        for k in (2, 3):
            assert math.isclose(dp_kmeans(pts, k)[0], best_sse(pts, k), rel_tol=1e-9)
