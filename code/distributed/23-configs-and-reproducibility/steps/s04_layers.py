"""A new file: one config from four layers, the dataclass's defaults, the team's file, the experiment's file and the
command line, each overriding the ones before; then which layer set each value."""
import json
import tempfile
from pathlib import Path

from lab.configs import ConfigError, load_config, origin_table
from tiny import TrainConfig

with tempfile.TemporaryDirectory() as root:
    team, experiment = Path(root) / "team.json", Path(root) / "experiment.json"
    team.write_text(json.dumps({"lr": 0.01, "batch": 64, "steps": 400}))
    experiment.write_text(json.dumps({"lr": 0.003, "seed": 7}))
    config = load_config(TrainConfig, team, experiment, ["seed=8", "steps=300"])
    print(config)
    for name, value, origin in origin_table(config):
        print(f"  {name:6s} {value!s:44s} {origin}")

    for line in (["steps=3e2"], ["steps=three"], ["lr=1"]):
        try:
            print(line, "->", load_config(TrainConfig, team, line).lr)
        except ConfigError as error:
            print(line, "-> ConfigError:", error)
