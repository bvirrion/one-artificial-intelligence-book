"""Reference run: the ablation of s12 on Catch and CartPole, 5 seeds each, cached. About 10 minutes the first time."""
import json
from pathlib import Path

from lab.rl_stats import bootstrap_ci, iqm
from lab.runcache import atomic_json, cache_dir, fingerprint

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
STEP = HERE / "steps/s12_ablation.py"
names = {}
exec(STEP.read_text(encoding="utf8").split('\n\nif __name__ == "__main__":')[0], names)
cache_dir().mkdir(exist_ok=True)
cache = cache_dir() / f"rl08-ablation-{fingerprint(STEP)}.json"
if not cache.exists():
    areas = {task: {name: [sum(c) / len(c) for c in (names["train"](parts, task, seed) for seed in range(5))]
                    for name, parts in names["VARIANTS"].items()} for task in ("Catch", "CartPole")}
    atomic_json(areas, cache)
areas = json.loads(cache.read_text(encoding="utf8"))
for task, rows in areas.items():
    lines = ["variant,y,iqm,low,high"]
    for y, (name, xs) in enumerate(rows.items()):
        low, high = bootstrap_ci(xs, iqm)
        lines.append(f"{name},{y},{iqm(xs):.4f},{low:.4f},{high:.4f}")
    (OUT / f"ablation_{task.lower()}.csv").write_text("\n".join(lines) + "\n", encoding="utf8")
