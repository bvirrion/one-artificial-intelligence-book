"""Shared by the figure scripts: a step's definitions, the output folder, and a cache for the slower runs."""
import json
from pathlib import Path

from lab.runcache import atomic_json, cache_dir, fingerprint

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "reinforcement-learning" / HERE.name


def load(step):
    """The step's text above its last block, executed: its functions and classes, without its prints."""
    names = {}
    exec((HERE / "steps" / f"{step}.py").read_text(encoding="utf8").rsplit("\n\n\n", 1)[0], names)
    return names


def cached(tag, step, compute):
    """compute() once per version of the step, this script and common.py; kept in .lab-cache as JSON."""
    key = fingerprint(HERE / "steps" / f"{step}.py", Path(__file__), HERE / "figures" / f"fig_{tag}.py")
    path = cache_dir() / f"rl14-{tag}-{key}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(compute(), path)
    return json.loads(path.read_text())


def write_rows(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    text = [",".join(header)] + [",".join(x if isinstance(x, str) else f"{x:.4g}" for x in row) for row in rows]
    (OUT / name).write_text("\n".join(text) + "\n")
