"""The results file the write-up quotes: every number read from the cached runs, at full
precision, with step counts as integers (a step count prints without decimals)."""
import json
import statistics
from pathlib import Path

from criteria import CLAIMS, verdict
from grokking import DECAYS, EVERY, FRACTIONS, HOLD, MAIN, first, run, split
from lab.gpt import GPT, GPTConfig
from scipy import stats

HERE = Path(__file__).resolve().parents[1]
CONFIDENCE = 0.95


def interval(xs):
    m, se = statistics.mean(xs), statistics.stdev(xs) / len(xs) ** 0.5
    half = stats.t.ppf((1 + CONFIDENCE) / 2, len(xs) - 1) * se
    return round(m), round(m - half), round(m + half)


def collect():
    out = {"setting": dict(MAIN), "main": {}, "fraction": {}, "decay": {}, "width": {},
           "verdict": {}}
    _, _, train, mirror = split(MAIN["p"], MAIN["fraction"], 0)
    net = GPT(GPTConfig(vocab_size=MAIN["p"] + 1, d=MAIN["d"], heads=4, layers=1,
                        block_size=3))
    out["setting"] |= {"level": 0.99, "confidence": CONFIDENCE, "every": EVERY, "hold": HOLD,
                       "parameters": sum(w.numel() for w in net.parameters()),
                       "train": int(train.sum()), "held": int((~train).sum()),
                       "mirrored": int((~train & mirror).sum()),
                       "mirror share": float((~train & mirror).sum() / (~train).sum())}
    for s in range(5):
        log = run(seed=s)
        fit = first(log, "train")
        i = log["step"].index(fit)
        out["main"][f"seed {s}"] = {"fit": fit, "gen": first(log, "test"),
                                    "test at fit": log["test"][i],
                                    "mirrored at fit": log["mirrored"][i],
                                    "unmirrored at fit": log["unmirrored"][i]}
    gens = [v["gen"] for v in out["main"].values()]
    out["main"]["mean"], out["main"]["low"], out["main"]["high"] = interval(gens)
    for f in FRACTIONS:
        g = [first(run(fraction=f, seed=s), "test") for s in range(5 if f == 0.3 else 3)]
        fits = [first(run(fraction=f, seed=s), "train") for s in range(len(g))]
        out["fraction"][str(f)] = {"fraction": f, "fit": fits, "gen": g,
                                   "reached": sum(x is not None for x in g),
                                   "median": statistics.median(g) if None not in g else None}
    for w in DECAYS:
        logs = [run(decay=w, seed=s) for s in range(3)]
        out["decay"][str(w)] = {"decay": w, "gen": [first(log, "test") for log in logs],
                                "end": [log["test"][-1] for log in logs]}
    for d in (64, 128):
        log = run(d=d)
        out["width"][str(d)] = {"d": d, "fit": first(log, "train"),
                               "gen": first(log, "test")}
    out["verdict"] = {c.name: verdict(c.name)[0] for c in CLAIMS}
    return out


def flat(tree, prefix=""):
    """Path keys such as main/seed 0/gen, for the number checker."""
    out = {}
    for k, v in tree.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out |= flat(v, key + "/")
        elif isinstance(v, list):
            out |= {f"{key}/{i}": x for i, x in enumerate(v)}
        else:
            out[key] = v
    return out


def write():
    (HERE / "results").mkdir(exist_ok=True)
    tree = collect()
    (HERE / "results" / "results.json").write_text(json.dumps(tree, indent=1) + "\n")
    return flat(tree)
