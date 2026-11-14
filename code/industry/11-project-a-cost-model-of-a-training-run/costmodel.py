"""A cost model of a training run: compute from the record, the final run at a price, the
programme around it, a year of serving, and how the total moves with each assumption. Every
assumed input is a (low, base, high) range; nothing here reads the network."""
import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


@dataclass
class TrainingRun:
    name: str
    params: float           # all parameters
    active: float           # parameters used for each token (all of them in a dense model)
    tokens: float           # training tokens
    gpu_hours: float        # as the record states them
    stated_flop: float | None = None


def runs():
    return {r["run"]: TrainingRun(r["run"], float(r["params"]), float(r["active"]),
                                  float(r["tokens"]), float(r["gpu_hours"]),
                                  float(r["stated_flop"]) if r["stated_flop"] else None)
            for r in load("runs.csv")}


def run_flop(run, params=None):
    """Training compute by the rule 6 x parameters x tokens, with the active parameters."""
    return 6 * (run.active if params is None else params) * run.tokens


def achieved(run, flop):
    """FLOP/s each GPU delivered on average over the stated GPU-hours."""
    return flop / (run.gpu_hours * 3600)


def final_run_cost(run, price):
    return run.gpu_hours * price


def ranges():
    """Every input as (low, base, high), from data/industry/cost_inputs.csv."""
    return {r["item"]: tuple(float(r[k]) for k in ("low", "base", "high"))
            for r in load("cost_inputs.csv")}


def programme_cost(x, gpu_hours):
    """The final run, experiments and failed runs as multiples of it, data, and a year of
    staff. Works on numbers or on NumPy arrays of draws alike."""
    final = gpu_hours * x["gpu_hour_price"]
    compute = final * (1 + x["experiments"] + x["failures"])
    return compute + x["data"] + x["staff"] * x["loading"] * x["median_wage"]


def cost_per_million(price, tokens_per_second):
    """Serving cost of a million tokens from a GPU-hour's price and the GPU's throughput."""
    return price / (tokens_per_second * 3600 / 1e6)


def demand(plateau, days=365, ramp=60, seed=11):
    """Generated tokens a day: a logistic ramp to a plateau after launch, weekends 15 % lower,
    and noise of up to 10 % either way."""
    gen = random.Random(seed)
    return [plateau / (1 + math.exp(-(d - ramp) / 15)) * (0.85 if d % 7 in (5, 6) else 1.0)
            * gen.uniform(0.9, 1.1) for d in range(days)]


def serving_year(daily_tokens, cost_per_m):
    return sum(daily_tokens) / 1e6 * cost_per_m


def tornado(fn, rng):
    """Each input set to its low and its high, the others at base; largest swing first."""
    base = {k: v[1] for k, v in rng.items()}
    rows = [(k, fn({**base, k: lo}), fn({**base, k: hi})) for k, (lo, _, hi) in rng.items()]
    return sorted(rows, key=lambda r: -abs(r[2] - r[1]))


def monte_carlo(fn, rng, n=10_000, seed=0):
    """fn on n joint draws, each input triangular on its (low, base, high), independently."""
    gen = np.random.default_rng(seed)
    draws = {k: gen.triangular(lo, b, hi, n) if lo < hi else np.full(n, b)
             for k, (lo, b, hi) in rng.items()}
    return fn(draws)


def acceptance(flop_fn, cost_fn, record, peak):
    """The project's test, written before the rest: the model reproduces both records as they
    round their figures, and no run delivers more than the hardware's peak."""
    ds, ll = record["DeepSeek-V3"], record["Llama 3.1 405B"]
    return {"DeepSeek-V3: $5.576M at $2 a GPU-hour": round(cost_fn(ds, 2.0)) == 5_576_000,
            "Llama 3.1 405B: 3.8e25 FLOP": f"{flop_fn(ll):.1e}" == f"{ll.stated_flop:.1e}",
            "no run above peak": all(achieved(r, flop_fn(r)) < peak for r in record.values())}
