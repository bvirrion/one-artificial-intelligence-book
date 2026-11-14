"""Write the chart data of ch. 2 from the harness's cached replies: the permutation null of B - A on 1,200 tasks, power
against items for the paired and unpaired tests, interval coverage against the number of wordings, and the twenty
sampled variants against their baseline."""
import sys
from pathlib import Path

import numpy as np
from lab.assistant import assistant
from lab.evalstats import mean_ci, paired_diff, power_paired
from lab.harness import Decoding, LabModel, Suite, run
from lab.tasks import make_tasks

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "steps"))
from templates import template_suite  # noqa: E402

OUT = ROOT / "figdata/evaluation/02-comparing-models-statistically"
OUT.mkdir(parents=True, exist_ok=True)
a = LabModel(*assistant("base", turns=3), "A")
b = LabModel(*assistant("base"), "B")

# 1. The permutation null of s05.
suite = Suite.from_tasks("compare", make_tasks(1200, seed=21))
sa, sb = (np.array(list(run(suite, m).per_item().values())) for m in (a, b))
d = sb - sa
null = (np.random.default_rng(0).choice((-1.0, 1.0), size=(10_000, len(d))) * d).mean(axis=1)
values, counts = np.unique(np.round(null * 1200).astype(int), return_counts=True)  # steps of 2/1200
rows = [f"{v / 1200:.5f},{c}" for v, c in zip(values, counts, strict=True)]
(OUT / "null.csv").write_text("diff,count\n" + "\n".join(rows) + "\n", encoding="utf8")

# 2. Power against items, with the per-task spreads of s07.
pairs = []
for seed in range(1, 21):
    s = Suite.from_tasks(f"tasks-{seed}", make_tasks(600, seed=seed))
    pa, pb = (run(s, m).per_item() for m in (a, b))
    pairs += [(pa[k], pb[k]) for k in pa]
pairs = np.array(pairs)
sd_p = (pairs[:, 1] - pairs[:, 0]).std()
sd_u = np.sqrt(pairs[:, 0].var() + pairs[:, 1].var())
rows = [f"{n},{power_paired(sd_p, 0.01, n):.4f},{power_paired(sd_u, 0.01, n):.4f},"
        f"{power_paired(sd_p, 0.03, n):.4f},{power_paired(sd_u, 0.03, n):.4f}" for n in range(100, 24001, 100)]
(OUT / "power.csv").write_text("n,p01,u01,p03,u03\n" + "\n".join(rows) + "\n", encoding="utf8")

# 3. Coverage of naive and clustered intervals against the number of wordings, 600 tasks per eval.
res = run(template_suite(), b).records
score = np.array([r["score"] for r in res])
wording = np.array([r["cluster"] for r in res])
names, truth = sorted(set(wording)), score.mean()
rng = np.random.default_rng(7)
rows = []
for c in (5, 10, 15, 20, 30, 40, 50):
    per = 600 // c if 600 // c <= 50 else 50
    naive = clustered = 0
    for _ in range(1000):
        picked = rng.choice(names, size=c, replace=False)
        keep = np.concatenate([rng.choice(np.flatnonzero(wording == w), per, replace=False) for w in picked])
        naive += mean_ci(score[keep]).covers(truth)
        clustered += mean_ci(score[keep], clusters=wording[keep]).covers(truth)
    rows.append(f"{c},{per},{naive / 1000:.3f},{clustered / 1000:.3f}")
(OUT / "coverage.csv").write_text("wordings,per,naive,clustered\n" + "\n".join(rows) + "\n", encoding="utf8")

# 4. The twenty sampled variants of s11 against their baseline.
sampled = suite.replace(decoding=Decoding(temperature=0.7))
runs = [run(sampled, b, seeds=(s,)).per_item() for s in range(21)]
keys = list(runs[0])
rows = []
for v in range(1, 21):
    t = paired_diff([runs[v][k] for k in keys], [runs[0][k] for k in keys])
    iv = t.interval
    rows.append(f"{v},{iv.estimate:.4f},{iv.low:.4f},{iv.high:.4f},{iv.high - iv.estimate:.4f},"
                f"{iv.estimate - iv.low:.4f},{t.p:.4f},{int(t.p < 0.05)}")
(OUT / "variants.csv").write_text("variant,diff,low,high,ep,em,p,below\n" + "\n".join(rows) + "\n", encoding="utf8")
