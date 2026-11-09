"""Exercise 1: one config file, two ways of overriding it, a misspelt key, and the config hash of each."""
import json
import tempfile
from pathlib import Path

from lab import researchkit, tracker
from lab.configs import ConfigError

with tempfile.TemporaryDirectory() as tmp:
    a, b = Path(tmp) / "a.json", Path(tmp) / "b.json"
    a.write_text(json.dumps({"lr": 0.006, "steps": 20}))
    b.write_text(json.dumps({"steps": 20, "lr": 0.006}))  # the same keys, in the other order
    runs = {"file a": researchkit.create(tmp, a), "file b": researchkit.create(tmp, b),
            "file a, lr=0.008": researchkit.create(tmp, a, lr=0.008),
            "no file, lr=0.006 steps=20": researchkit.create(tmp, lr=0.006, steps=20)}
    for label, run_id in runs.items():
        record = tracker.load_run(tmp, run_id)
        print(f"{label:28s} lr {record['config']['lr']}  config hash {record['config_hash']}")
    try:
        researchkit.create(tmp, a, learning_rate=0.008)
    except ConfigError as e:
        print(f"ConfigError: {e}")
