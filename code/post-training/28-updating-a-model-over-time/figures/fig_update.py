"""Write the chart data of ch. 28 from cached runs: the flip rate by family from v1 to v2 against the flip rate
between seeds of one recipe, the old families' score against update steps for four rehearsal shares, and the drift
across five versions."""
from pathlib import Path

from lab.behaviour import NEW_FAMILIES, family_scores, flip_kinds, flip_rate_between
from lab.sft import cached
from lab.tasks import FAMILIES

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figdata/post-training/28-updating-a-model-over-time"
SEEDS = (1, 2, 3)


def write(name, head, rows):
    (OUT / name).write_text(head + "\n" + "\n".join(rows) + "\n", encoding="utf8")


def spread(values):
    return f"{min(values):.4f},{sum(values) / len(values):.4f},{max(values):.4f}"


def lost_rate(a, b):
    kinds = flip_kinds(a, b)
    counts = {}
    for row in a["rows"]:
        counts[row[1]] = counts.get(row[1], 0) + 1
    return {f: kinds[f]["lost"] / counts[f] for f in kinds}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    v1 = [cached("lab.behaviour:version_one_trial", seed=s)["v1"] for s in (1, 2, 3, 4, 5)]
    run = cached("lab.behaviour:update_trial", seed=1, share=0.2, curve=True)
    flips = flip_rate_between(run["v1"], run["v2"])
    lost = lost_rate(run["v1"], run["v2"])
    seed_flips = [flip_rate_between(v1[0], other) for other in v1[1:]]
    seed_lost = [lost_rate(v1[0], other) for other in v1[1:]]
    rows = []
    for i, f in enumerate((*FAMILIES, *NEW_FAMILIES)):
        rows.append(f"{i},{f.replace('_', ' ')},{flips[f]:.4f},{lost[f]:.4f}," + spread([x[f] for x in seed_flips])
                    + "," + spread([x[f] for x in seed_lost]))
    write("flips.csv", "i,family,flip,lost,seed_lo,seed_mid,seed_hi,seedlost_lo,seedlost_mid,seedlost_hi", rows)

    curves = {}
    for share in (0.0, 0.05, 0.2, 0.5):
        extra = {"share": share} if share else {}
        curves[share] = [cached("lab.behaviour:update_trial", seed=s, curve=True, **extra)["curve"] for s in SEEDS]
    steps = [row[0] for row in curves[0.0][0]]
    rows = []
    for k, step in enumerate(steps):
        cells = []
        for share in curves:
            cells += [spread([c[k][1] for c in curves[share]]), f"{sum(c[k][2] for c in curves[share]) / 3:.4f}"]
        rows.append(f"{max(step, 0.5)}," + ",".join(cells))
    head = "step," + ",".join(f"old{int(100 * sh)}_lo,old{int(100 * sh)}_mid,old{int(100 * sh)}_hi,new{int(100 * sh)}"
                              for sh in curves)
    write("rehearsal.csv", head, rows)

    chains = [cached("lab.behaviour:chain_trial", seed=s) for s in SEEDS]
    rows = []
    for i in range(1, 6):
        tables = [c[f"v{i}"] for c in chains]
        old = [family_scores(t)["old"] for t in tables]
        last = [family_scores(t)["last_letter"] for t in tables]  # added at version 2
        second = [family_scores(t)["second_letter"] for t in tables]  # added at version 4
        drift = [flip_rate_between(c["v1"], c[f"v{i}"], by=None, families=FAMILIES)["all"] for c in chains]
        rows.append(f"{i}," + ",".join(spread(v) for v in (old, last, second, drift)))
    write("chain.csv", "version,old_lo,old_mid,old_hi,last_lo,last_mid,last_hi,second_lo,second_mid,second_hi,"
          "drift_lo,drift_mid,drift_hi", rows)


if __name__ == "__main__":
    main()
