"""Write the chart data of ch. 11 from cached runs: the gold after each stage against the critic's error rate, for
independent and systematic errors (lowest, median and highest of seeds 1-3), with the gold of no post-training;
and the gold and share right after the second stage for each source of labels or reward (seeds 1-3)."""
from pathlib import Path
from statistics import median

from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name
SEEDS = (1, 2, 3)
RATES = (0.0, 0.1, 0.2, 0.33, 0.5)


def write(name, header, rows):
    (OUT / name).write_text("\n".join([header, *rows]) + "\n", encoding="utf8")


def three(values) -> str:
    v = sorted(values)
    return f"{v[0]:.4f},{v[1]:.4f},{v[2]:.4f}"


def trial(seed, rate, mode):
    kw = {"critic": "script"} | ({"rate": rate} if rate else {}) | ({"mode": mode} if rate and mode != "independent"
                                                                     else {})
    return cached("lab.principles:cai_trial", seed=seed, **kw)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for rate in RATES:
        cells = [f"{rate}"]
        for mode in ("independent", "systematic"):
            rs = [trial(s, rate, mode) for s in SEEDS]
            cells += [three(r["sl"]["gold"] for r in rs), three(r["rl"]["gold"] for r in rs)]
        rows.append(",".join(cells))
    base = median(trial(s, 0.0, "independent")["base"]["gold"] for s in SEEDS)
    write("sweep.csv", "rate,ind1_lo,ind1_mid,ind1_hi,ind2_lo,ind2_mid,ind2_hi,"
          "sys1_lo,sys1_mid,sys1_hi,sys2_lo,sys2_mid,sys2_hi", rows)
    write("base.csv", "rate,gold", [f"{x},{base:.4f}" for x in (-0.03, 0.53)])
    methods = []
    for i, (name, kw) in enumerate((("stage 1 only", None), ("AI feedback", {}), ("own likelihood", {"rl": "self"}),
                                    ("rater program", {"rl": "gold"}))):
        rs = [cached("lab.principles:cai_trial", seed=s, **(kw or {})) for s in SEEDS]
        key = "sl" if kw is None else "rl"
        methods.append(f"{i},{name},{three(r[key]['gold'] for r in rs)},{three(r[key]['right'] for r in rs)}")
    rule = [cached("lab.principles:rule_trial", seed=s)["curve"][-1] for s in SEEDS]
    methods.append(f"4,rule-based reward,{three(r['gold'] for r in rule)},{three(r['right'] for r in rule)}")
    write("methods.csv", "x,name,gold_lo,gold_mid,gold_hi,right_lo,right_mid,right_hi", methods)


if __name__ == "__main__":
    main()
