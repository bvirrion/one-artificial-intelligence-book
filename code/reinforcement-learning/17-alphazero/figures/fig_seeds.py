"""Five seeds of the loop: the error of the raw net and of the net with 50 simulations at every iteration, and the
four players of s07 on the test positions. The runs come from the cache (about 40 s each the first time)."""
import numpy as np
from common import load, write_rows

ns = load("s09_noise")
positions, seeds = ns["test_positions"](100), range(5)
runs = [ns["trained"](seed) for seed in seeds]
logs = np.array([[row[3:5] for row in log] for _, log in runs])  # seed x iteration x (raw, searched)
rows = []
for it in range(logs.shape[1]):
    raw, searched = logs[:, it, 0], logs[:, it, 1]
    rows.append([it + 1, np.median(raw), raw.min(), raw.max(), np.median(searched), searched.min(), searched.max()])
write_rows("loop.csv", ["iteration", "raw", "raw_lo", "raw_hi", "search", "search_lo", "search_hi"], rows)
errors = {name: [] for name in ("raw net", "net + 50", "playouts 50", "playouts 400")}
for seed, (net, _) in zip(seeds, runs, strict=True):
    rng = np.random.default_rng(seed)
    errors["raw net"].append(ns["error_rate"](lambda g, net=net: ns["raw_move"](net, g), positions))
    errors["net + 50"].append(ns["error_rate"](
        lambda g, net=net: ns["best_move"](ns["search"](g, lambda x: ns["evaluate"](net, x), 50)), positions))
    for sims in (50, 400):
        errors[f"playouts {sims}"].append(ns["error_rate"](
            lambda g, s=sims, r=rng: ns["best_move"](ns["search"](g, ns["playout_evaluator"](r), s)), positions))
    print(seed, {k: v[-1] for k, v in errors.items()}, flush=True)
write_rows("players.csv", ["player", "position", "median", "lo", "hi", "seeds"],
           [[name, i, np.median(v), min(v), max(v), " ".join(f"{x:.2f}" for x in v)]
            for i, (name, v) in enumerate(errors.items())])
