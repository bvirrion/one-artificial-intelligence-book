"""A new file: `reproduce`, which reruns a recorded run from its directory and says what differs. The run below was
recorded with its config, its data hash and what lab.configs.capture saw, but launched from a shell that had changed
the kernels; the launcher did not record that variable."""
import dataclasses
import json
import tempfile
from pathlib import Path

from lab import tracker
from lab.configs import load_config
from lab.runcache import ROOT
from tiny import TrainConfig, run_child


def record(root, config, **env):
    run = tracker.start_run(root, "three-weeks-ago", dataclasses.asdict(config), data=[ROOT / config.data], code=[])
    result = run_child(config, **env)
    (run.dir / "result.json").write_text(json.dumps(result._asdict()))
    run.finish()
    return run.id


def reproduce(root, run_id, **env):
    """Rerun `run_id` from its record; returns the differences in data, weights and captured environment."""
    saved = tracker.load_run(root, run_id)
    old = json.loads((Path(root) / run_id / "result.json").read_text())
    config = load_config(TrainConfig, ("run.json", saved["config"]))
    new = run_child(config, **env)._asdict()
    differences = {"data": tracker.file_hash([ROOT / config.data]) != saved["data"],
                   "weights": new["weights"] != old["weights"], "val": new["val"] - old["val"]}
    a, b = ({**c["vars"], "cpu_capability": c["cpu_capability"]} for c in (old["captured"], new["captured"]))
    differences["environment"] = {k: (a[k], b[k]) for k in a if a[k] != b[k]}
    return differences


with tempfile.TemporaryDirectory() as root:
    run_id = record(root, TrainConfig(lr=0.01), ATEN_CPU_CAPABILITY="default")
    first = reproduce(root, run_id)
    again = reproduce(root, run_id, **{k: old for k, (old, new) in first["environment"].items() if k.isupper()})
    for label, found in (("as recorded:", first), ("with the variables the capture names:", again)):
        print("reproduce,", label)
        for key, value in found.items():
            print(f"  {key:11s} {value}")
