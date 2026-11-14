import hashlib
import json
from pathlib import Path

from lab.evalstats import paired_diff
from recipe import NEW, runs

REGISTERED = "a641e60dedccfa57"  # the plan's digest, recorded before any of its seeds ran
text = (Path(__file__).parent / "plan.json").read_bytes()
digest = hashlib.sha256(text).hexdigest()[:16]
print(f"plan.json {digest}: {'as registered' if digest == REGISTERED else 'CHANGED'}")
plan = json.loads(text)
seeds = range(*plan["seeds"])
new, control = runs(NEW, seeds), runs({**NEW, "warmup": 0}, seeds)
iv = paired_diff(new, control).interval
print(f"warm-up - control, paired over seeds {seeds.start}-{seeds.stop - 1}: "
      f"{100 * iv.estimate:+.2f} [{100 * iv.low:+.3f}, {100 * iv.high:+.2f}] points")
refuted = iv.high < plan["floor"]
print(f"prediction '{plan['prediction']}': {'refuted' if refuted else 'not refuted'}")
print(f"warm-up helped on {sum(a > b for a, b in zip(new, control, strict=True))} seeds, "
      f"hurt on {sum(a < b for a, b in zip(new, control, strict=True))}")
