"""Exercise 8: should the environment be part of the config hash? Two hashes for the same config on one and two
threads: one over the config alone, one over the config and the captured environment."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.configs import canonical, config_hash  # noqa: E402
from tiny import TrainConfig, run_child  # noqa: E402

config = TrainConfig(lr=0.01)
for threads in ("1", "2"):
    run = run_child(config, OMP_NUM_THREADS=threads)
    both = hashlib.sha256((canonical(config) + json.dumps(run.captured, sort_keys=True)).encode()).hexdigest()[:12]
    print(f"{threads} thread(s): config hash {config_hash(config)}, with the environment {both}, "
          f"weights {run.weights}, val {run.val:.6f}")
