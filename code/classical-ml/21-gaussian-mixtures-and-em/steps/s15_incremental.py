import numpy as np


def logpdf(z, mu, sd):
    return -0.5 * ((z[..., None] - mu) / sd) ** 2 - np.log(sd * np.sqrt(2 * np.pi))


def posterior(z, w, mu, sd):
    a = np.log(w) + logpdf(z, mu, sd)
    a = a - a.max(-1, keepdims=True)
    return np.exp(a) / np.exp(a).sum(-1, keepdims=True)


def loglik(z, w, mu, sd):
    a = np.log(w) + logpdf(z, mu, sd)
    top = a.max(1)
    return float((top + np.log(np.exp(a - top[:, None]).sum(1))).sum())


def m_step(s):
    """From the totals (n_k, sum of z, sum of z^2) per component to the maximum-likelihood parameters."""
    n, m, q = s
    mu = m / n
    return n / n.sum(), mu, np.sqrt(q / n - mu**2)


def stats(z, r):
    return np.array([r.sum(0), (r * z[:, None]).sum(0), (r * z[:, None] ** 2).sum(0)])


def standard(z, theta, passes):
    out = []
    for _ in range(passes):
        theta = m_step(stats(z, posterior(z, *theta)))
        out.append(loglik(z, *theta))
    return out


def incremental(z, theta, passes):
    """One standard iteration first; then one point at a time: swap its share of the totals, then an M step."""
    r = posterior(z, *theta)
    s = stats(z, r)
    theta = m_step(s)
    out = [loglik(z, *theta)]
    for _ in range(passes - 1):
        for i in range(len(z)):
            new = posterior(z[i], *theta)
            s += np.array([new - r[i], (new - r[i]) * z[i], (new - r[i]) * z[i] ** 2])
            r[i] = new
            theta = m_step(s)
        out.append(loglik(z, *theta))
    return out, theta


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    y = rng.random(1000) < 0.3  # generated as in Neal and Hinton: weight 0.3 on N(-0.2, 0.1^2), the rest N(0, 1)
    z = np.where(y, rng.normal(-0.2, 0.1, 1000), rng.normal(0.0, 1.0, 1000))
    start = (np.array([0.5, 0.5]), np.array([1.0, -1.0]), np.array([1.0, 1.0]))  # their starting values
    a = standard(z, start, 60)
    b, theta = incremental(z, start, 60)
    top = max(max(a), max(b))
    for name, curve in (("standard", a), ("incremental", b)):
        reached = next((p + 1 for p, v in enumerate(curve) if v > top - 0.1), None)
        print(f"{name:11s}: log-likelihood after 5, 10, 20 passes {[round(curve[p - 1], 1) for p in (5, 10, 20)]};"
              f" within 0.1 of the maximum after {reached} passes")
    w, mu, sd = theta
    print(f"maximum {top:.2f} at weight {w[1]:.3f}, means {mu.round(3).tolist()}, deviations {sd.round(3).tolist()}")
