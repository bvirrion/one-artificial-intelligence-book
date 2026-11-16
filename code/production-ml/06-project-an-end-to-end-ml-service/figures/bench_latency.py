"""Measured data for chapter 6's latency chart and weekend problem: where a request's time goes, what a model
costs per prediction as it grows, and the latency percentiles under open-loop load.

Not run by tools/figdata.sh, as its digits depend on the machine and on its load. Run from the chapter directory:
    OMP_NUM_THREADS=1 nice -n 19 ../../../.venv/bin/python figures/bench_latency.py
Writes figdata/production-ml/06-project-an-end-to-end-ml-service/measured_{parts,model,load}.csv and .meta files.
"""
import csv
import os
import platform
import sys
import threading
import time
import urllib.error
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "exercises"))
os.chdir(HERE / "exercises")
import service as S  # noqa: E402
from lab.shopservice import ScoringService, get, post, serve  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
PORT = 0  # any free port: a fixed one can be held by another program's connection
META = (f"machine {platform.machine()}; {os.cpu_count()} logical cores, one thread per process "
        f"(OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')}); laptop under WSL2; "
        f"python {platform.python_version()}, lightgbm {lgb.__version__}; measured {time.strftime('%Y-%m-%d')}")


def percentiles(ms):
    return [round(float(v), 3) for v in np.percentile(ms, [50, 90, 99])]


def timed(fn, n):
    ms = []
    for i in range(n):
        t0 = time.perf_counter()
        fn(i)
        ms.append(1000 * (time.perf_counter() - t0))
    return ms


def parts(reg):
    svc = ScoringService(reg, "order-risk", S.store)
    orders, n = S.ORDERS, 2_000
    rows = {}
    rows["feature reads"] = timed(lambda i: [S.store.get_online(int(orders[i % 721]["card_id"]), v,
                                                                int(orders[i % 721]["ts"])) for v in S.VIEWS], n)
    rows["features (reads and frame)"] = timed(lambda i: svc.features(orders[i % 721]), n)
    frames = [svc.features(orders[i]) for i in range(721)]
    rows["model call"] = timed(lambda i: svc.booster.predict(frames[i % 721]), n)
    server = serve(svc, PORT)
    url = f"http://127.0.0.1:{server.server_port}"
    rows["HTTP round trip (health)"] = timed(lambda i: get(url + "/health"), n)
    rows["whole request (score)"] = timed(lambda i: post(url + "/score", orders[i % 721]), n)
    server.shutdown()
    server.server_close()
    with (OUT / "measured_parts.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["code", "part", "p50_ms", "p90_ms", "p99_ms", "mean_ms"])
        for code, (name, ms) in enumerate(rows.items()):
            out.writerow([code, name, *percentiles(ms), round(float(np.mean(ms)), 3)])
    (OUT / "measured_parts.meta").write_text(META + f"; {n} calls each, serial, day-270 orders cycled\n")


def node_visits(booster, k):
    """Sum over the first k trees of the mean depth of their leaves: comparisons per prediction."""
    total = 0.0
    for tree in booster.dump_model()["tree_info"][:k]:
        depths, stack = [], [(tree["tree_structure"], 0)]
        while stack:
            node, d = stack.pop()
            if "leaf_value" in node and "left_child" not in node:
                depths.append(d)
            else:
                stack += [(node["left_child"], d + 1), (node["right_child"], d + 1)]
        total += float(np.mean(depths))
    return total


def model_sweep(reg):
    svc = ScoringService(reg, "order-risk", S.store)
    frames = [svc.features(S.ORDERS[i]) for i in range(721)]
    day = pd.concat(frames, ignore_index=True)
    rng = np.random.default_rng(0)
    rows = np.flatnonzero(S.train)
    sample = rng.choice(rows, 20_000, replace=False)
    with (OUT / "measured_model.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["leaves", "trees", "node_visits", "p50_ms", "p90_ms", "p99_ms", "batch_us_per_row"])
        for leaves in (7, 31, 127):
            params = {**S.PARAMS, "n_estimators": 2_000, "num_leaves": leaves, "min_child_samples": 5}
            model = lgb.LGBMClassifier(**params).fit(S.X.iloc[sample], S.y[sample])
            booster = model.booster_
            for k in (50, 100, 300, 1_000, 2_000):
                ms = timed(lambda i, k=k, b=booster: b.predict(frames[i % 721], num_iteration=k), 400)
                batch = min(timed(lambda i, k=k, b=booster: b.predict(day, num_iteration=k), 5))
                out.writerow([leaves, k, round(node_visits(booster, k), 1), *percentiles(ms),
                              round(1000 * batch / len(day), 2)])
                f.flush()
    (OUT / "measured_model.meta").write_text(META + "; 400 one-row predictions per point, trained on 20,000 "
                                             "rows (min_child_samples=5)\n")


def load(reg):
    svc = ScoringService(reg, "order-risk", S.store)
    server = serve(svc, PORT)
    url = f"http://127.0.0.1:{server.server_port}/score"
    rng = np.random.default_rng(0)
    with (OUT / "measured_load.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["rate", "p50_ms", "p90_ms", "p99_ms", "timed_out"])
        for rate in (10, 20, 40, 60, 70, 80):
            starts = np.cumsum(rng.exponential(1 / rate, 1_000))
            ms = np.full(len(starts), np.inf)

            def send(i, t0, ms=ms):
                try:
                    post(url, S.ORDERS[i % 721], timeout=10.0)
                    ms[i] = 1000 * (time.perf_counter() - t0)
                except (TimeoutError, urllib.error.URLError):
                    pass

            origin, threads = time.perf_counter(), []
            for i, start in enumerate(starts):
                time.sleep(max(0.0, origin + start - time.perf_counter()))
                threads.append(threading.Thread(target=send, args=(i, origin + start)))
                threads[-1].start()
            for t in threads:
                t.join()
            out.writerow([rate, *percentiles(ms), int(np.isinf(ms).sum())])
            f.flush()
    server.shutdown()
    server.server_close()
    (OUT / "measured_load.meta").write_text(META + "; 1,000 requests per rate, Poisson arrivals (open loop), "
                                            "client timeout 10 s, latency from the scheduled arrival\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reg = S.registry()
    which = sys.argv[1:] or ["parts", "model", "load"]
    for name in which:
        {"parts": parts, "model": model_sweep, "load": load}[name](reg)
        print("wrote", name)


if __name__ == "__main__":
    main()
