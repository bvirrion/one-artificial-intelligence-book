import json
import resource
import subprocess
import sys
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

from lab.run import manifest
from lab.runcache import cache_dir
from lab.runplan import plan
from lab.scaling import GridPoint, Prediction, bootstrap_law, fit_best, flops_per_token, loo_error, size_of, small_pool

TARGET = GridPoint.tier("G5", 2**22)
rows = small_pool(size_of(GridPoint.tier("G4", 2**20)), 2**20)
at = (size_of(TARGET), TARGET.tokens)
fits = {}
print(f"{'form':10s}{'rmse':>7s}{'loo':>7s}{'target':>8s}{'90 % interval':>17s}  parameters")
for form in ("hoffmann", "kaplan", "line"):  # the rule, fixed here: predict with the lowest leave-one-out error
    law, samples = fit_best(rows, form), bootstrap_law(rows, form, n=1000, seed=0)
    low, high = samples.interval(*at, level=0.9)
    fits[form] = (loo_error(rows, form), law.predict(*at), low, high)
    shown = ", ".join(f"{k} {v:.3g}" for k, v in law.params.items())
    print(f"{form:10s}{law.rmse:7.3f}{fits[form][0]:7.3f}{fits[form][1]:8.3f}{low:9.3f} to {high:.3f}  {shown}")
chosen = min(fits, key=lambda form: fits[form][0])
print(f"chosen by leave-one-out error: {chosen}, {fits[chosen][1]:.3f} "
      f"({fits[chosen][2]:.3f} to {fits[chosen][3]:.3f})")

G4 = [r for r in rows if r["name"] == "G4" and r["tokens_seen"] == 2**20]  # the largest small runs: the rate
flop_rate = sum(flops_per_token(GridPoint.tier("G4", 2**20)) * 2**20 / r["seconds"] for r in G4) / len(G4)
sheet = plan(TARGET.config(), TARGET.tokens, flop_rate / flops_per_token(TARGET), eval_fraction=64 / (3 * 16 * 100))
with tempfile.TemporaryDirectory() as tmp:  # the memory of five updates of the target, in a process of its own
    m = Path(tmp) / "manifest.json"
    m.write_text(json.dumps(manifest(replace(TARGET.config(), steps=5, eval_every=5))))  # a card needs an evaluation
    subprocess.run([sys.executable, "-m", "lab.run", str(Path(tmp) / "run"), "--manifest", str(m)], check=True,
                   capture_output=True)
rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024  # MiB, the child's peak resident memory
path = cache_dir() / "pretraining-26" / "prediction.json"
if not path.exists():  # written once, before the big run; a rerun of this step reads it and changes nothing
    path.parent.mkdir(parents=True, exist_ok=True)
    rivals = {f: fits[f][1] for f in fits if f != chosen} | {"persistence": min(r["held_out"] for r in rows),
                                                             "ch20 floor": 2.845, "ch20 kaplan": 2.712}  # ch. 20
    Prediction(asdict(TARGET), "held_out", *fits[chosen][1:], level=0.9, rivals=rivals,
               plan={"seconds": sum(sheet.lines.values()), "rss_mib": rss, "form": chosen},
               fitted_on=[f"{r['name']}-{r['tokens_seen']}-{r['point']['seed']}-{r['digest']}" for r in rows]
               ).write(path)
p = Prediction.read(path)
print(f"on the record: {p.quantity} {p.point:.3f}, {p.level:.0%} interval {p.low:.3f} to {p.high:.3f}, "
      f"{len(p.fitted_on)} runs; sha256 beside it")
print("rivals: " + ", ".join(f"{k} {v:.3f}" for k, v in p.rivals.items()))
print(f"plan: {p.plan['seconds']:.0f} s for the loop, {p.plan['rss_mib']:.0f} MiB at peak")
