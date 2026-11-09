import numpy as np

TRUE = {"w": np.array([0.4, 0.6]), "mu": np.array([-1.0, 2.0]), "sd": np.array([1.0, 1.5])}


def sample(n=600, seed=0):
    """Generated: pick a component with probability w, then draw from its Gaussian."""
    rng = np.random.default_rng(seed)
    z = rng.choice(2, n, p=TRUE["w"])
    return TRUE["mu"][z] + TRUE["sd"][z] * rng.normal(size=n), z


def densities(x, w, mu, sd):
    """w_k N(x | mu_k, sd_k^2) for every point and component: shape (n, 2)."""
    return w * np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


def loglik(x, w, mu, sd):
    return float(np.log(densities(x, w, mu, sd).sum(1)).sum())


def e_step(x, w, mu, sd):
    """Responsibilities: the posterior probability of each component, given each point."""
    d = densities(x, w, mu, sd)
    return d / d.sum(1, keepdims=True)


def m_step(x, r):
    """Weighted maximum likelihood: each point counts r_ik towards component k."""
    nk = r.sum(0)
    mu = (r * x[:, None]).sum(0) / nk
    sd = np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / nk)
    return {"w": nk / len(x), "mu": mu, "sd": sd}


def em(x, params, iters=1000, tol=1e-6):
    history = [loglik(x, **params)]
    for _ in range(iters):
        params = m_step(x, e_step(x, **params))
        history.append(loglik(x, **params))
        assert history[-1] >= history[-2] - 1e-9, "the log-likelihood fell"
        if history[-1] - history[-2] < tol:
            break
    return params, history


if __name__ == "__main__":
    x, z = sample()
    print(f"{len(x)} points, {np.mean(z == 0):.3f} from component 0")
    print(f"log-likelihood at the true parameters: {loglik(x, **TRUE):.2f}")
    start = {"w": np.array([0.5, 0.5]), "mu": np.array([0.0, 1.0]), "sd": np.array([1.0, 1.0])}
    print(f"log-likelihood at a guess:            {loglik(x, **start):.2f}")
    r = e_step(np.array([-3.0, 0.3, 4.0]), **TRUE)
    print("responsibilities of component 0 at x = -3, 0.3, 4:", np.round(r[:, 0], 3).tolist())
    new = m_step(x, e_step(x, **start))
    print("after one E and M step:", {k: np.round(v, 3).tolist() for k, v in new.items()},
          f"log-likelihood {loglik(x, **new):.2f}")
    fitted, history = em(x, start)
    print(f"EM: {len(history) - 1} iterations, log-likelihood", [round(h, 2) for h in history[:4]], "...",
          round(history[-1], 2))
    print("fitted:", {k: np.round(v, 3).tolist() for k, v in fitted.items()})
