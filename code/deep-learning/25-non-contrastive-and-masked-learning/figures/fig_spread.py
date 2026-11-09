"""The collapse detector every 10 steps for three runs of s03_no_stop, from the lab cache, as a CSV."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s02_simsiam import trained  # noqa: E402

OUT = HERE.parents[2] / "figdata/deep-learning" / HERE.name
RUNS = {"stop": {}, "no_stop": {"stop": False}, "no_stop_bn": {"stop": False, "output_bn": True}}

if __name__ == "__main__":
    columns = {name: dict(trained(**changes)[1]["spreads"]) for name, changes in RUNS.items()}
    steps = sorted(columns["stop"])
    rows = [",".join([str(s)] + [f"{columns[name][s]:.4f}" for name in RUNS]) for s in steps]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "spread.csv").write_text("step," + ",".join(RUNS) + "\n" + "\n".join(rows) + "\n",
                                    encoding="utf8")
