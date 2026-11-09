"""A new file: the settings as a frozen dataclass, read from a JSON file: one object, printable, that cannot change
once the run has started."""
import dataclasses
import json
import tempfile
from pathlib import Path

from tiny import TrainConfig

with tempfile.TemporaryDirectory() as root:
    path = Path(root) / "experiment.json"
    path.write_text(json.dumps({"lr": 0.01, "seed": 2}))
    config = TrainConfig(**json.loads(path.read_text()))
    print(config)
    try:
        config.lr = 0.1
    except dataclasses.FrozenInstanceError as error:
        print("FrozenInstanceError:", error)

    path.write_text(json.dumps({"lr_rate": 0.01, "seed": 2}))
    try:
        TrainConfig(**json.loads(path.read_text()))
    except TypeError as error:
        print("TypeError:", error)
