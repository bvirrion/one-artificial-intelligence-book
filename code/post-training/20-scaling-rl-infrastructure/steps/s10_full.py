import time

import torch
from lab.env_kit import AddEnv, env_rl, policy_score, start_policy
from lab.rl_infra import Config, run_system


def one_process(updates, every):
    """env_kit.env_rl with the score taken every `every` updates; scoring time not counted."""
    torch.manual_seed(1)
    model, tok = start_policy("add", 900, 1)
    points, clock = [], {"start": time.perf_counter(), "aside": 0.0}

    def log(u, m):
        t = time.perf_counter()
        score = policy_score(m, tok, AddEnv(), 200)
        points.append((t - clock["start"] - clock["aside"], score))
        clock["aside"] += time.perf_counter() - t

    env_rl(model, tok, AddEnv(), updates, every=every, log=log)
    return points


if __name__ == "__main__":  # the workers import this file: run only in the learner
    print("seconds and score at updates 50, 100, 150, 200 on this laptop")
    row = one_process(200, 50)
    print("one process      ", "  ".join(f"{t:5.1f} {s:.2f}" for t, s in row))
    for i, mode in enumerate(("sync", "async")):
        h = run_system(Config(updates=200, measure_every=50, mode=mode, port=31400 + 10 * i))
        row = [(p["wall"], p["score"]) for p in h.points[1:]]
        print(f"three, {mode:10}", "  ".join(f"{t:5.1f} {s:.2f}" for t, s in row))
