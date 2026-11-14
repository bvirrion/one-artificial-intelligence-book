"""Data for chapter 5's history chart, exact: the score of each prompt version v1 to v6 on the 200 cases at
temperature 0, with its interval, and the gate's verdict on each change against the last accepted version (s05)."""
import io
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "agents" / HERE.name


def main():
    sys.path.insert(0, str(HERE / "steps"))
    with redirect_stdout(io.StringIO()):
        s05 = runpy.run_path(str(HERE / "steps" / "s05_gate.py"), run_name="figure")
    run, gate, suite, feature = s05["run"], s05["gate"], s05["SUITE"], s05["as_model"]
    rows = ["step,version,score,low,high,verdict,base,accepted,rejected"]
    base = run(suite, feature("v1"))
    for step, version in enumerate(("v1", "v2", "v3", "v4", "v5", "v6")):
        res = run(suite, feature(version))
        verdict = "start" if version == "v1" else gate(base, res)[0]
        iv = res.score()["all"]
        kept = f"{iv.estimate:.3f}" if verdict != "reject" else "nan"
        dropped = f"{iv.estimate:.3f}" if verdict == "reject" else "nan"
        rows.append(f"{step},{version},{iv.estimate:.3f},{iv.low:.3f},{iv.high:.3f},{verdict},{base.name[-2:]},"
                    f"{kept},{dropped}")
        base = res if verdict == "accept" else base
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "changes.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
