import numpy as np

RUNS, ARMS, DIM, PULLS = 500, 5, 5, 2000


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


rng = np.random.default_rng(1)
theta = unit(rng.normal(size=(RUNS, ARMS, DIM)))
rows = np.arange(RUNS)


def means_of(x):
    """The win probability of each arm for context x: linear, within [0.1, 0.9]."""
    return 0.5 + 0.4 * (theta @ x[:, :, None])[:, :, 0]


def lin_choice(A, b, x, alpha):
    """A linear model per arm, and an optimism bonus from its uncertainty."""
    inverse = np.linalg.inv(A)
    fitted = (inverse @ b[:, :, :, None])[:, :, :, 0]
    x_ = x[:, None, :, None]
    width = np.sqrt((x_.transpose(0, 1, 3, 2) @ inverse @ x_)[:, :, 0, 0])
    return (x[:, None, :] * fitted).sum(axis=2) + alpha * width


def run(alpha, use_context=True, spread=1.0):
    A = np.tile(np.eye(DIM), (RUNS, ARMS, 1, 1))
    b = np.zeros((RUNS, ARMS, DIM))
    regret = np.zeros(PULLS)
    for t in range(PULLS):
        x = unit(np.eye(DIM)[0] + spread * rng.normal(size=(RUNS, DIM)))
        seen = x if use_context else np.tile(unit(np.ones(DIM)), (RUNS, 1))
        a = lin_choice(A, b, seen, alpha).argmax(axis=1)
        means = means_of(x)
        regret[t] = (means.max(axis=1) - means[rows, a]).mean()
        r = (rng.random(RUNS) < means[rows, a]).astype(float)
        A[rows, a] += seen[:, :, None] * seen[:, None, :]
        b[rows, a] += r[:, None] * seen
    return regret


print("                       contexts: varied (spread 1)   nearly fixed (spread 0.1)")
print("regret per pull, last 200")
for name, alpha, ctx in [("ignores the context", 1.0, False), ("context, no bonus", 0.0, True),
                         ("context, bonus 1.0", 1.0, True)]:
    wide, narrow = run(alpha, ctx, 1.0), run(alpha, ctx, 0.1)
    print(f"{name:24s} {wide[-200:].mean():20.3f} {narrow[-200:].mean():24.3f}")
