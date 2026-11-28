"""Write the chart data of the six invented papers of Book 21, chapter 21, from the seeded simulations in
python/iv_papers.py."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "python"))
import iv_papers as P  # noqa: E402

OUT = ROOT / "figdata/interviews-2/21-paper-discussion"
OUT.mkdir(parents=True, exist_ok=True)


def write(name, header, rows):
    (OUT / name).write_text(header + "\n" + "\n".join(",".join(f"{v:.6g}" for v in r) for r in rows) + "\n",
                            encoding="utf8")


# Paper A: math accuracy against training steps, the reported seed of each arm.
b, m = P.a_reported()
steps, acc_b = P.a_curve(b[0], seed=1)
_, acc_m = P.a_curve(m[0], seed=2)
write("a_curve.csv", "step,baseline,method", zip(steps, acc_b, acc_m, strict=True))

# Paper B: validation loss against learning rate for the method; the baseline's one point.
method, base_point, _ = P.paper_b()
write("b_sweep.csv", "lr,loss", zip(P.B_LRS, method, strict=True))
write("b_base.csv", "lr,loss", [(1e-4, base_point)])

# Paper C: accuracy by the year a problem was published.
c = P.c_summary()
write("c_years.csv", "year,method,baseline", [(y, 100 * a, 100 * bb) for y, a, bb in c["by_year"]])

# Paper D: agreement with people by length difference.
d = P.d_summary()
write("d_buckets.csv", "bucket,agree", [(i + 1, 100 * acc) for i, (_, _, _, acc) in enumerate(d["buckets"])])

# Paper E: the three gains and the paper's power-law fit, drawn to 10^22 FLOPs.
e = P.e_summary()
write("e_gains.csv", "compute,gain", zip(P.E_COMPUTE, e["gains"], strict=True))
a, k = e["gain_fit"]
cs = np.logspace(17, 22, 11)
write("e_fit.csv", "compute,gain", [(cc, a * cc ** (-k)) for cc in cs])

# Paper F: validation loss of both arms, the curriculum at its middle seed.
t = np.arange(1000, 30_001, 1000, dtype=float)
write("f_curves.csv", "step,baseline,curriculum",
      zip(t, P.f_curve(t, "baseline"), P.f_curve(t, "curriculum"), strict=True))
