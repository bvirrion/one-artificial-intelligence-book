"""A new file: a config file, one command, and the run directory it leaves. The identifier is random, so the output
shows the record without it."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from lab import tracker
from lab.runcache import ROOT

with tempfile.TemporaryDirectory() as tmp:
    config, root = Path(tmp) / "cfg.json", Path(tmp) / "runs"
    config.write_text(json.dumps({"lr": 0.006, "steps": 60}))
    command = [sys.executable, "-m", "lab.researchkit", "launch", str(config), "seed=1", "--root", str(root)]
    run_id = subprocess.run(command, capture_output=True, text=True, check=True, cwd=ROOT / "code").stdout.strip()
    record = tracker.load_run(root, run_id)
    print(f"identifier: {len(run_id)} hex digits; files: {sorted(p.name for p in (root / run_id).iterdir())}")
    for key in ("schema", "status", "config_hash", "lock", "result"):
        print(f"{key:12s} {record[key]}")
    print(f"{'config':12s} " + ", ".join(f"{k}={v}" for k, v in record["config"].items()))
    print(f"{'data':12s} {record['data'][:12]}...")
    print(f"{'code':12s} {record['code'][:12]}..., over {len(record['code_files'])} files")
