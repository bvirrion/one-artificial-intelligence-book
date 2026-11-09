import json
import resource
import sys

from lab.run import manifest
from lab.runcache import atomic_json, cache_dir, cached_run
from lab.scaling import GridPoint, Prediction

TARGET = GridPoint.tier("G5", 2**22)
OUT = cache_dir() / "pretraining-26"
Prediction.read(OUT / "prediction.json")  # no prediction on file, or a changed one: the run does not start
if not (OUT / "target.json").exists():
    atomic_json(manifest(TARGET.config()), OUT / "target.json")  # the run's configuration, as lab.run reads it
command = [sys.executable, "-m", "lab.run", str(OUT / "big"), "--manifest", str(OUT / "target.json")]
cold = not (OUT / "big" / "result.json").exists()
cached_run("pretraining-26/big", command, outputs=("/result.json",))  # one cold run, about seven minutes
if cold:  # the process's peak memory can only be read by the process that waited for it, once
    atomic_json({"rss_mib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024}, OUT / "memory.json")
run = json.loads((OUT / "big" / "result.json").read_text(encoding="utf8"))
log = [json.loads(line) for line in (OUT / "big" / "log.jsonl").read_text(encoding="utf8").splitlines()]
vals = [x["val"] for x in log if "val" in x]
print(f"{TARGET.name} on {TARGET.tokens:,} tokens through lab.run: {run['updates']:,} updates, "
      f"{len(vals)} evaluations, resumed at {run['resumed_at']}, fingerprint {run['digest']}")
print(f"held-out loss {run['held_out']:.4f}; the loop took {run['seconds']:.0f} s; peak memory "
      f"{json.loads((OUT / 'memory.json').read_text(encoding='utf8'))['rss_mib']:.0f} MiB")
