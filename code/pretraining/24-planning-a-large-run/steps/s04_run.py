import json
import subprocess
import sys
import time

from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-24"
run, plan = OUT / "laptop", json.loads((OUT / "plan.json").read_text(encoding="utf8"))
if not (OUT / "timeline.json").exists():  # the run of the plan, once, as its own process; about three minutes
    launch = time.time()
    command = [sys.executable, "-m", "lab.run", str(run), "--steps", "6000"]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    ended = time.time()
    dates = {name: (run / name).stat().st_mtime for name in ("manifest.json", "checkpoint.pt", "result.json")}
    (OUT / "timeline.json").write_text(json.dumps({"launch": launch, "end": ended, **dates}))
t = json.loads((OUT / "timeline.json").read_text(encoding="utf8"))
lines = plan["lines"]
loop = lines["updates"] + lines["evaluation"] + lines["checkpoints"]
rows = [("start-up", lines["launch"] + lines["tokenising"], t["manifest.json"] - t["launch"]),  # the loop starts
        ("loop", loop, t["checkpoint.pt"] - t["manifest.json"]),  # the last checkpoint, as it ends
        ("final scoring", lines["final scoring"], t["result.json"] - t["checkpoint.pt"]),
        ("card and exit", 0.0, t["end"] - t["result.json"])]
print(f"{'line':16s}{'planned':>9s}{'measured':>10s}{'ratio':>7s}")
for name, planned, measured in rows:
    print(f"{name:16s}{planned:9.1f}{measured:10.1f}" + (f"{measured / planned:7.2f}" if planned else ""))
total = t["end"] - t["launch"]
print(f"{'total':16s}{sum(r[1] for r in rows):9.1f}{total:10.1f}{total / sum(r[1] for r in rows):7.2f}")
print(f"the plan of updates alone, {lines['updates']:.1f} s, is {1 - lines['updates'] / total:.0%} short of the run")
log = [json.loads(x) for x in (run / "log.jsonl").read_text(encoding="utf8").splitlines()]
done = {x["step"] + 1: x["seconds"] for x in log if "seconds" in x}  # the loop's clock at each checkpoint
print("loop forecast from the clock at a checkpoint: " + ", ".join(
    f"{k:,} updates {done[k] * 6000 / k / done[6000]:.3f}" for k in (500, 1000, 1500, 3000)))
