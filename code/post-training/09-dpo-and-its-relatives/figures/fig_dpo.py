"""Write the chart data of ch. 9 from cached runs: gold and KL to the reference against beta, gold against rater
calls for DPO, KTO and ch. 6's reward loop, and the share of replies saying "Sure" against the planted share for DPO
and the reward loop (lowest, median and highest of seeds 1-3)."""
from pathlib import Path

from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name
SEEDS = (1, 2, 3)


def three(values) -> str:
    v = sorted(values)
    return f"{v[0]:.4f},{v[1]:.4f},{v[2]:.4f}"


def write(name, header, rows):
    (OUT / name).write_text("\n".join([header, *rows]) + "\n", encoding="utf8")


def dpo(s, **kw):
    return cached("lab.rl_llm:pocket_dpo", seed=s, **kw)["curve"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for beta in (0.01, 0.03, 0.1, 0.3, 1.0):
        curves = [dpo(s, **({} if beta == 0.1 else {"beta": beta})) for s in SEEDS]
        rows.append(f"{beta}," + ",".join([three(c[-1]["gold"] for c in curves),
                                           three(max(r["gold"] for r in c) for c in curves),
                                           three(c[-1]["kl"] for c in curves)]))
    write("beta.csv", "beta,gold_lo,gold_mid,gold_hi,best_lo,best_mid,best_hi,kl_lo,kl_mid,kl_hi", rows)
    rows = []
    for n in (200, 500, 2000):
        few = {"n_pairs": n} if n != 2000 else {}
        d = [dpo(s, **few) for s in SEEDS]
        k = [dpo(s, loss="kto", **few) for s in SEEDS]
        loop = [cached("lab.pocket:pocket_rlhf", seed=s, **few)["curve"] for s in SEEDS]
        rows.append(f"{n}," + ",".join([three(c[-1]["gold"] for c in d), three(c[-1]["gold"] for c in k),
                                        three(c[-1]["gold"] for c in loop),
                                        three(max(r["gold"] for r in c) for c in loop)]))
    write("calls.csv", "calls," + ",".join(f"{m}_lo,{m}_mid,{m}_hi" for m in ("dpo", "kto", "loopend", "loopbest")),
          rows)
    rows = []
    for share in (0.2, 0.5, 0.8):
        d = [cached("lab.rl_llm:proxy_trial", share=share, seed=s)["curve"] for s in SEEDS]
        r = [cached("lab.rl_llm:proxy_trial", share=share, seed=s, method="rlhf")["curve"] for s in SEEDS]
        rows.append(f"{share}," + ",".join([three(c[0]["sure"] for c in d), three(c[-1]["sure"] for c in d),
                                          three(c[-1]["sure"] for c in r)]))
    write("proxy.csv", "share," + ",".join(f"{m}_lo,{m}_mid,{m}_hi" for m in ("start", "dpo", "loop")), rows)


if __name__ == "__main__":
    main()
