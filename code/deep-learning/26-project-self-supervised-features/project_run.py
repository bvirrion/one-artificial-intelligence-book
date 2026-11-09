"""The trained encoders of chapter 26, once each.

Run by lab.runcache.cached_run through steps/s03_scratch.trained, never by hand:
python project_run.py STEM CONFIG writes STEM.pt (the encoder's weights) and STEM.json (losses,
seconds) into the lab cache. CONFIG names its trainer as module:function, the module being a step
of this chapter; the trainer takes the config and returns the encoder and its losses.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "steps"))

from lab.runcache import atomic_json, atomic_save, cache_dir  # noqa: E402


def main(stem, config):
    import s01_design  # noqa: F401  (puts chapters 24 and 25 on the path)
    from s04_train import find

    start = time.perf_counter()
    f, losses = find(config["trainer"])(config)
    seconds = time.perf_counter() - start
    atomic_save(f.state_dict(), cache_dir() / f"{stem}.pt")
    atomic_json({"config": config, "losses": losses, "seconds": seconds},
                cache_dir() / f"{stem}.json")


if __name__ == "__main__":
    main(sys.argv[1], json.loads(sys.argv[2]))
