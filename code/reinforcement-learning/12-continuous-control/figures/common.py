"""Shared by the cached reference runs of this chapter: load a step's definitions, cache each run on its own."""
import json
import time
from pathlib import Path

from lab.runcache import atomic_json, cache_dir, fingerprint

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
LAB = [HERE.parents[1] / "lab" / m for m in ("rl_control.py", "rl_replay.py", "rl_ppo.py")]


def load(step):
    """Everything a step defines, without running its printed part."""
    names = {}
    text = (HERE / "steps" / step).read_text(encoding="utf8")
    exec(text[:text.index("\nagent = ")] if "\nagent = " in text else text[:text.index("\nhistory = ")], names)
    return names


def cached(tag, step, fn):
    """fn() once per tag and step contents; the result and the CPU seconds it took, kept in .lab-cache."""
    cache_dir().mkdir(exist_ok=True)
    path = cache_dir() / f"rl12-{tag}-{fingerprint(HERE / 'steps' / step, Path(__file__), *LAB)}.json"
    if not path.exists():
        start = time.process_time()
        result = fn()
        atomic_json({"result": result, "seconds": time.process_time() - start}, path)
    return json.loads(path.read_text(encoding="utf8"))


def write_bands(path, xs, curves):
    """One CSV: x, then the median and the 25th and 75th percentiles over seeds of each named set of curves."""
    from lab.rl_stats import curve_band
    bands = {name: curve_band(rows) for name, rows in curves.items()}
    with open(path, "w", encoding="utf8") as f:
        f.write("steps," + ",".join(f"{n},{n}_low,{n}_high" for n in bands) + "\n")
        for k, x in enumerate(xs):
            f.write(f"{x}," + ",".join(f"{m[k]:.1f},{lo[k]:.1f},{hi[k]:.1f}" for m, lo, hi in bands.values()) + "\n")
