"""Chart data: recall and invented objects on the balanced probe along each DPO run (s08)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import nll  # noqa: E402
from lab import vlm  # noqa: E402
from post import load, probe_items, run, yes_rates  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
curves = {"absent": run("dpo-absent")["curve"], "balanced": run("dpo-balanced")["curve"],
          "nll": nll.result()["curve"]}
with open(OUT / "curves.csv", "w", encoding="utf8") as f:
    f.write("step," + ",".join(f"{k}_recall,{k}_invented" for k in curves) + "\n")
    start = yes_rates(load("eager"), vlm.vlm("stage2")[1], *probe_items())  # step 0
    f.write("0" + f",{start[0]:.1f},{start[1]:.1f}" * len(curves) + "\n")
    for rows in zip(*curves.values(), strict=True):
        f.write(f"{rows[0][0]}," + ",".join(f"{r:.1f},{i:.1f}" for _, r, i in rows) + "\n")
