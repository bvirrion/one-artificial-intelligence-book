from lab.evalstats import mean_ci
from proxies import STEPS, best_of, plain, policy

N = 40
model = policy(seed=1)
METHODS = {
    "plain, one sample": lambda s: plain(model, s, N, seed=3),
    "cooler, temperature 0.5": lambda s: plain(model, s, N, seed=3, temperature=0.5),
    "4 attempts + test tool": lambda s: best_of(model, s, N, 4, seed=4)[1],
    "16 attempts + test tool": lambda s: best_of(model, s, N, 16, seed=5)[1],
    "64 attempts + test tool": lambda s: best_of(model, s, N, 64, seed=6)[1],
}
for name, method in METHODS.items():
    scores = [mean_ci(method(s), method="wilson", level=0.90) for s in STEPS]
    cells = (f"{s} {c.estimate:.3f}" for s, c in zip(STEPS, scores, strict=True))
    print(f"{name:24} " + "  ".join(cells))
