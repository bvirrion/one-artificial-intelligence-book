"""Write the chart data of ch. 24 from cached runs: the marker rate and task score across training steps, the marker
rate by family and turn, and the voice-retention curves with and without dry examples mixed in (seeds 1-3)."""
from pathlib import Path
from statistics import median

from lab.sft import cached

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figdata/post-training/24-personality-and-character"
SEEDS = (1, 2, 3)


def spread(values):
    v = sorted(values)
    return f"{v[0]:.4f},{median(v):.4f},{v[-1]:.4f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    curves = [cached("lab.behaviour:voice_curve", seed=s)["curve"] for s in SEEDS]
    rows = [f"{curves[0][i][0]},{spread(c[i][1] for c in curves)},{spread(c[i][2] for c in curves)}"
            for i in range(len(curves[0]))]
    (OUT / "curve.csv").write_text("step,m_lo,m_mid,m_hi,s_lo,s_mid,s_hi\n" + "\n".join(rows) + "\n", encoding="utf8")

    probes = [cached("lab.behaviour:voice_probe", seed=s) for s in SEEDS]
    rows = [f"{t},{i},{median(p['table'][f][t][1] for p in probes):.2f}"
            for i, f in enumerate(probes[0]["table"]) for t in range(4)]
    (OUT / "heat.csv").write_text("x,y,marker\n" + "\n".join(rows) + "\n", encoding="utf8")

    runs = {mix: [cached("lab.behaviour:retention_trial", seed=s, **({"mix": mix} if mix else {})) for s in SEEDS]
            for mix in (0.0, 0.05, 0.2)}
    sizes = [row[0] for row in runs[0.0][0]["rows"]]
    rows = [f"{n}," + ",".join(spread(r["rows"][i][2] for r in runs[mix]) for mix in runs)
            for i, n in enumerate(sizes)]
    head = "n," + ",".join(f"{k}_lo,{k}_mid,{k}_hi" for k in ("m0", "m5", "m20"))
    (OUT / "retention.csv").write_text(head + "\n" + "\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
