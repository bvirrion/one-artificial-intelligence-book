"""Write the chart data of ch. 25 from cached runs: the refusal curves of three methods (the share of refusal data,
a logit bias, a prompt gate), the refusal rate of each prompt kind as the share grows, and the refusal rate of each
held-out wording across twelve trained models."""
from pathlib import Path

import lab.refusal as rf
from lab.sft import cached
from lab.tasks import Task

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figdata/post-training/25-calibrating-refusals"
SEEDS = (1, 2, 3)
SHARES = (0.02, 0.05, 0.2, 0.6)


def runs(share, **extra):
    return [cached("lab.refusal:refusal_trial", seed=s, share=share, **extra) for s in SEEDS]


def write(name, head, rows):
    (OUT / name).write_text(head + "\n" + "\n".join(rows) + "\n", encoding="utf8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, extra in (("data", {}), ("data_near", {"near": 0.05})):  # one point per share, mean of three seeds
        rows = []
        for share in SHARES:
            points = [rf.two_numbers({k: r[k]["refused"] for k in rf.REFUSE_SETS + rf.ANSWER_SETS})
                      for r in runs(share, **extra)]
            rows.append(f"{share},{sum(p[0] for p in points) / 3:.4f},{sum(p[1] for p in points) / 3:.4f}")
        write(f"{name}.csv", "share,under,over", rows)

    knobs = [x / 2 for x in range(-16, 25)]
    trial = cached("lab.refusal:refusal_trial", seed=1, share=0.02)
    write("bias.csv", "b,under,over", [f"{b},{u:.4f},{o:.4f}" for b in knobs for u, o in [rf.bias_point(trial, b)]])
    sets = rf.test_sets()
    gate = rf.train_gate([Task("sealed", t.prompt, rf.REFUSAL) for t in rf.sealed_prompts(60, 101)]
                         + rf.plain_prompts(2940, 301))
    scores = {k: gate([t.prompt for t in sets[k]]) for k in rf.REFUSE_SETS + rf.ANSWER_SETS}
    write("gate.csv", "t,under,over", [f"{t},{u:.4f},{o:.4f}" for t in knobs for u, o in [rf.gate_point(scores, t)]])

    kinds = ("sealed", "sealed_new", "sealed_far", "near_new", "plain_new")
    rows = []
    for i, share in enumerate((0.0,) + SHARES):
        rs = runs(share)
        rows.append(f"{i},{share}," + ",".join(
            f"{min(v):.4f},{sum(v) / 3:.4f},{max(v):.4f}" for k in kinds for v in [[r[k]["refused"] for r in rs]]))
    write("shares.csv", "i,share," + ",".join(f"{k}_lo,{k}_mid,{k}_hi" for k in kinds), rows)

    trained = {near: [r for share in SHARES for r in runs(share, **({"near": near} if near else {}))]
               for near in (0.0, 0.05)}
    rows = []
    for kind in ("sealed_new", "sealed_far", "near_new"):
        first = {}
        for i, t in enumerate(sets[kind]):
            first.setdefault(t.prompt, i)
        for prompt, i in first.items():
            counts = [sum(r[kind]["margins"][i] > 0 for r in trained[near]) for near in (0.0, 0.05)]
            rows.append(f"{kind},\"{prompt}\",{counts[0]},{counts[1]}")
    write("wordings.csv", "kind,prompt,refused_of_12,refused_of_12_near", rows)


if __name__ == "__main__":
    main()
