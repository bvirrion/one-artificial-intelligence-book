"""Write the chart data of ch. 11: pass@k and pass^k against k for three agents; success
against tokens per trial for the four agents, with the frontier marked."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "steps"))
from agents import run  # noqa: E402

OUT = ROOT / "figdata/evaluation/11-evaluating-agents"
OUT.mkdir(parents=True, exist_ok=True)
names = {"rule": "rule", "careful": "careful", "model": "model", "model, greedy": "greedy"}
res = {n: run(n) for n in names}
rows = ["k," + ",".join(f"at_{names[n]},hat_{names[n]}" for n in ("rule", "careful", "model"))]
for k in range(1, 6):
    rows.append(f"{k}," + ",".join(f"{res[n].pass_at(k):.4f},{res[n].pass_hat(k):.4f}"
                                   for n in ("rule", "careful", "model")))
(OUT / "passk.csv").write_text("\n".join(rows) + "\n")
pts = []
for n, r in res.items():
    c = r.cost()
    pts.append((names[n], c["input_tokens"] + c["output_tokens"], r.success().estimate))
front = [p for p in pts if not any(o[2] >= p[2] and o[1] <= p[1] and o != p for o in pts)]
rows = ["agent,tokens,success,frontier"]
rows += [f"{a},{t:.1f},{s:.4f},{int((a, t, s) in front)}" for a, t, s in pts]
(OUT / "frontier.csv").write_text("\n".join(rows) + "\n")
