"""Write the chart data of ch. 17 from the cached runs: the gradient's noise to signal per baseline at two points of
training, the score against the number of samples per sum at a fixed 64 samples per update, and the share of
zero-advantage groups against updates, with the samples dynamic sampling draws (median and range of three seeds)."""
from pathlib import Path

from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name
SEEDS = (1, 2, 3)


def write(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text("\n".join([header, *rows]) + "\n", encoding="utf8")


def trio(values):
    low, mid, high = sorted(values)
    return [f"{mid:.4f}", f"{low:.4f}", f"{high:.4f}"]


def variance():
    rows = []
    for i, b in enumerate(("none", "batch", "group", "value")):
        cells = [str(i), b]
        for at in (0, 50):
            runs = [cached("lab.reasoning:gradient_stats", seed=s, **({"at": at} if at else {})) for s in SEEDS]
            stats = [r["value"]["400"] if b == "value" else r["baselines"][b] for r in runs]
            cells += trio(x["variance"] / x["signal"] for x in stats)
        rows.append(",".join(cells))
    write("variance.csv", "x,baseline,seed,seed_lo,seed_hi,mid,mid_lo,mid_hi", rows)


def group_size():
    rows = []
    for k in (2, 4, 8, 16, 32):
        kw = {} if k == 4 else {"k": k, "prompts": 64 // k}
        runs = [cached("lab.reasoning:group_trial", seed=s, **kw)["points"] for s in SEEDS]
        rows.append(",".join([str(k), *trio(r[5]["sampled"] for r in runs), *trio(r[20]["sampled"] for r in runs)]))
    write("group_size.csv", "k,at50,at50_lo,at50_hi,at200,at200_lo,at200_hi", rows)


def zero():
    plain = [cached("lab.reasoning:group_trial", seed=s)["rows"] for s in SEEDS]
    dynamic = [cached("lab.reasoning:group_trial", seed=s, dynamic=True)["rows"] for s in SEEDS]
    rows = []
    for end in range(10, 201, 10):  # means over windows of ten updates

        def window(r, key, end=end):
            return sum(row[key] for row in r[end - 10:end]) / 10

        rows.append(",".join([str(end), *trio(window(r, "zero") for r in plain),
                              *trio(window(r, "samples") / 64 for r in dynamic)]))
    write("zero.csv", "update,zero,zero_lo,zero_hi,draws,draws_lo,draws_hi", rows)


if __name__ == "__main__":
    variance()
    group_size()
    zero()
