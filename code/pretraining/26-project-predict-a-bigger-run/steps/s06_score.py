import json

from lab.runcache import cache_dir
from lab.scaling import Prediction, score

OUT = cache_dir() / "pretraining-26"
p = Prediction.read(OUT / "prediction.json")
run = json.loads((OUT / "big" / "result.json").read_text(encoding="utf8"))
started = (OUT / "big" / "manifest.json").stat().st_mtime  # lab.run writes the manifest before its first update
s = score(p, run, started)  # raises if the prediction came second
print(f"written {(started - p.written) / 60:.1f} minutes before the run began; sha256 checked")
print(f"predicted {p.point:.3f} ({p.low:.3f} to {p.high:.3f}, {p.plan['form']}); actual {s['actual']:.4f}; "
      f"error {s['error']:+.3f}; inside the interval: {s['inside']}; interval score {s['score']:.3f}")
for name, error in sorted(s["rivals"].items(), key=lambda kv: abs(kv[1])):
    print(f"  rival {name:12s} {p.rivals[name]:.3f}  error {error:+.3f}")
memory = json.loads((OUT / "memory.json").read_text(encoding="utf8"))["rss_mib"]
took = run["seconds"]
print(f"time: planned {p.plan['seconds']:.0f} s, took {took:.0f} s, ratio {took / p.plan['seconds']:.2f}")
print(f"memory: planned {p.plan['rss_mib']:.0f} MiB, peak {memory:.0f} MiB, ratio {memory / p.plan['rss_mib']:.2f}")
