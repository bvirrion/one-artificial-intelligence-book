"""A result computed once per version of the code: exercises that train keep their numbers in the lab cache."""
import json
from pathlib import Path

from lab.runcache import ROOT, atomic_json, cache_dir, fingerprint

CHAPTER = Path(__file__).resolve().parents[1]


def cached(script, train, key=""):
    """train() -> a JSON-able result, stored under a name made from the code it uses and key."""
    steps = sorted((CHAPTER / "steps").glob("s*.py"))
    reused = [CHAPTER.parent / "24-contrastive-learning/steps" / f"{m}.py"
              for m in ("s01_views", "s02_matrix", "s04_train", "s05_probe")]
    files = [Path(script), *steps, *reused, ROOT / "code/lab/probe.py"]
    path = cache_dir() / f"dl25-exercise-{fingerprint(*files, key)}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(train(), path)
    return json.loads(path.read_text())
