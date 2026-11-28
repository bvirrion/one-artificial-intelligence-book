import hashlib
import json
from pathlib import Path


def verify(directory):
    """Problems with a sharded checkpoint, [] if it is whole: each listed shard
    exists with its size and SHA-256, the shards tile [0, numel) without a gap
    or an overlap, and no file is present that the manifest does not list."""
    d = Path(directory)
    m = json.loads((d / "manifest.json").read_text())
    problems, pos = [], 0
    for e in sorted(m["shards"], key=lambda e: e["offset"]):
        if e["offset"] != pos:
            problems.append(f"gap or overlap at element {pos}")
        pos = e["offset"] + e["length"]
        f = d / e["file"]
        if not f.exists():
            problems.append(f"missing {e['file']}")
            continue
        data = f.read_bytes()
        if len(data) != e["length"] * m["itemsize"]:
            problems.append(f"wrong size {e['file']}")
        elif hashlib.sha256(data).hexdigest() != e["sha256"]:
            problems.append(f"wrong hash {e['file']}")
    if pos != m["numel"]:
        problems.append(f"ends at {pos}, not {m['numel']}")
    listed = {e["file"] for e in m["shards"]} | {"manifest.json"}
    extra = [p.name for p in sorted(d.iterdir()) if p.name not in listed]
    return problems + [f"unlisted {name}" for name in extra]
