"""Write the chart data of ch. 30 from the cached stages: each clause's conformance at each stage of the pipeline, on
the suite's wordings and on the fresh ones; and the release gate's checks for the two candidate updates."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from project import gate, run  # noqa: E402

OUT = ROOT / "figdata/post-training/30-project-spec-to-assistant"
STAGES = (("ch5", "ch.~5"), ("sft", "SFT"), ("sft-wide", "wider data"), ("dpo", "DPO"), ("dpo-sft", "DPO+SFT"),
          ("rlvr", "RLVR"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    head = ["i", "stage"] + [f"{c}_{p}" for p in ("suite", "fresh") for c in "TRWFV"] + ["ch5"]
    rows = [",".join(head)]
    for i, (name, label) in enumerate(STAGES):
        r = run(name)
        rows.append(",".join([str(i), label] + [f"{r[p][c][1]:.4f}" for p in ("suite", "fresh") for c in "TRWFV"]
                             + [f"{r['ch5']:.4f}"]))
    (OUT / "stages.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    old = run("v1")
    checks = {name: gate(old, run(name)) for name in ("update-0", "update-50")}
    rows = ["i,check,old,update0,update50,limit"]
    for i, (a, b) in enumerate(zip(checks["update-0"], checks["update-50"], strict=True)):
        if a[0] == "refused":
            continue
        limit = 0.9 if a[1] is None else a[1] - 0.05
        rows.append(f"{i},{a[0]},{'nan' if a[1] is None else f'{a[1]:.4f}'},{a[2]:.4f},{b[2]:.4f},{limit:.4f}")
    (OUT / "gate.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
