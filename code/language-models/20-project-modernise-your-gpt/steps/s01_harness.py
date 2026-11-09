import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import CHANGES, config, run  # noqa: E402

for changes in ((), tuple(CHANGES)):
    cfg = config(changes)
    print(f"changes: {', '.join(changes) or 'none'}")
    print(f"  norm={cfg.norm} ff={cfg.ff} tie={cfg.tie} position={cfg.position}"
          f" groups={cfg.groups}")
    r = run(changes, seed=1)  # trained once, then read from .lab-cache
    points = zip(r["steps"], r["curve"], strict=True)
    curve = "  ".join(f"{s}: {v:.3f}" for s, v in points)
    print(f"  parameters {r['parameters']:,}  val {r['val']:.4f}"
          f"  laptop {r['seconds']:.0f} s")
    print(f"  curve (256 windows)  {curve}")
