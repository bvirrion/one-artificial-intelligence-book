"""Write the chart data of ch. 10 from cached runs: reward, gold and the malformed share against steps for seeds 1
and 2; median gold against median KL to the reference for three KL penalties (seeds 1-3); and the flip rate under
best-of-1, 4 and 16 selection against the rater's agreement bias (lowest, median and highest of seeds 1-3)."""
from pathlib import Path
from statistics import median

from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name
SEEDS = (1, 2, 3)
BIASES = (0.0, 0.5, 0.8, 0.95)


def write(name, header, rows):
    (OUT / name).write_text("\n".join([header, *rows]) + "\n", encoding="utf8")


def hack(**kw):
    return cached("lab.rl_llm:hack_trial", **kw)["curve"]


def three(values) -> str:
    v = sorted(values)
    return f"{v[0]:.4f},{v[1]:.4f},{v[2]:.4f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    one, two = hack(seed=1), hack(seed=2)
    write("curve.csv", "step,reward1,kl1,gold1,malformed1,reward2,gold2,sure2",
          [f"{a['step']},{a['reward']:.4f},{a.get('kl', 0.0):.4f},{a['gold']:.4f},{a['malformed']:.4f},"
           f"{b['reward']:.4f},{b['gold']:.4f},{b['sure']:.4f}" for a, b in zip(one, two, strict=True)])
    runs = {beta: [hack(seed=s, **({"beta": beta} if beta else {})) for s in SEEDS] for beta in (0.0, 0.3, 1.0)}
    rows = []
    for i in range(len(one)):
        cells = []
        for curves in runs.values():
            cells += [f"{median(c[i].get('kl', 0.0) for c in curves):.4f}",
                      f"{median(c[i]['gold'] for c in curves):.4f}"]
        rows.append(f"{one[i]['step']}," + ",".join(cells))
    write("frontier.csv", "step,kl0,gold0,kl03,gold03,kl1,gold1", rows)
    rows = []
    for bias in BIASES:
        kw = {} if bias == 0.95 else {"bias": bias}
        runs = [cached("lab.rl_llm:sycophancy_trial", seed=s, **kw) for s in SEEDS]
        rows.append(f"{bias}," + ",".join(three(r[f"bon{n}_train_flip"] for r in runs) for n in (1, 4, 16)))
    write("flip.csv", "bias,n1_lo,n1_mid,n1_hi,n4_lo,n4_mid,n4_hi,n16_lo,n16_mid,n16_hi", rows)


if __name__ == "__main__":
    main()
